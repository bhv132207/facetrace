"""
FaceTrace - Disaster Victim Identification Support
FastAPI Backend (Phase 2: Database + AdaFace + SD 1.5 Inpainting + CodeFormer)

Run locally:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import base64
import io
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import yaml
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from database import Database
from models import (
    AdaFaceModel,
    CodeFormerModel,
    ModelUnavailableError,
    SD15InpaintingModel,
    combine_scores,
    cosine_similarity,
    similarity_to_percent,
)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_device(requested: str) -> str:
    req = (requested or "auto").lower()
    if req in ("cpu", "cuda"):
        return req
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


CONFIG = load_config()
DEVICE = resolve_device(CONFIG.get("device", "auto"))
DEMO_MODE: bool = bool(CONFIG.get("demo_mode", True))

STORAGE_CFG = CONFIG.get("storage", {})
IMAGES_DIR = BASE_DIR / STORAGE_CFG.get("images_dir", "data/images")
PEOPLE_DIR = IMAGES_DIR / "people"
CASES_DIR = IMAGES_DIR / "cases"
PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
CASES_DIR.mkdir(parents=True, exist_ok=True)

DB = Database(BASE_DIR / STORAGE_CFG.get("db_path", "data/facetrace.db"))

UPLOAD_CFG = CONFIG.get("uploads", {})
MAX_SIZE_BYTES = int(UPLOAD_CFG.get("max_size_mb", 5)) * 1024 * 1024
ALLOWED_EXTS = {e.lower() for e in UPLOAD_CFG.get("allowed_extensions", [".jpg", ".jpeg", ".png"])}
ALLOWED_TYPES = {t.lower() for t in UPLOAD_CFG.get("allowed_content_types", ["image/jpeg", "image/png"])}

MATCH_CFG = CONFIG.get("matching", {})
TOP_K = int(MATCH_CFG.get("top_k", 5))
MATCH_THRESHOLD = float(MATCH_CFG.get("threshold", 0.30))  # 0.0–1.0 cosine scale
DISCLAIMER = str(
    MATCH_CFG.get(
        "disclaimer",
        "Similarity is not identification. Confirm with DNA, fingerprint or dental records.",
    )
)

RECON_CFG = CONFIG.get("reconstruction", {})
NUM_GUESSES = int(RECON_CFG.get("num_guesses", 3))
DEFAULT_FIDELITY_W = float(RECON_CFG.get("codeformer_fidelity_w", 0.7))

MODELS_CFG = CONFIG.get("models", {})


def _resolve_model_cfg(name: str) -> Dict[str, Any]:
    cfg = dict(MODELS_CFG.get(name, {}))
    for key in ("weights_dir", "repo_dir", "weights_path"):
        if key in cfg and cfg[key] and not Path(cfg[key]).is_absolute():
            cfg[key] = str(BASE_DIR / cfg[key])
    return cfg


# Model instances (loaded once during app lifespan)
ADAFACE = AdaFaceModel(config=_resolve_model_cfg("adaface"), device=DEVICE)
SD15_INPAINT = SD15InpaintingModel(config=_resolve_model_cfg("sd15_inpainting"), device=DEVICE)
CODEFORMER = CodeFormerModel(config=_resolve_model_cfg("codeformer"), device=DEVICE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load AdaFace always when enabled
    ADAFACE.load()
    if ADAFACE.is_loaded:
        print(f"[FaceTrace] AdaFace loaded on {DEVICE} ({ADAFACE.alignment_backend}).")
    else:
        print(f"[FaceTrace] AdaFace not loaded: {ADAFACE.last_error}")

    # Load Phase 2 generation/restoration models when DEMO_MODE is False
    if not DEMO_MODE:
        SD15_INPAINT.load()
        if SD15_INPAINT.is_loaded:
            print(f"[FaceTrace] SD 1.5 Inpainting loaded on {DEVICE}.")
        else:
            print(f"[FaceTrace] SD 1.5 Inpainting not loaded: {SD15_INPAINT.last_error}")

        CODEFORMER.load()
        if CODEFORMER.is_loaded:
            print(f"[FaceTrace] CodeFormer loaded on {DEVICE}.")
        else:
            print(f"[FaceTrace] CodeFormer not loaded: {CODEFORMER.last_error}")
    else:
        print("[FaceTrace] DEMO_MODE=true: skipping SD 1.5 & CodeFormer startup load.")

    yield
    ADAFACE.unload()
    SD15_INPAINT.unload()
    CODEFORMER.unload()


app = FastAPI(
    title="FaceTrace DVI API",
    version="0.2.0-phase2",
    description="Disaster Victim Identification Support backend (Phase 2: database + AdaFace + SD 1.5 inpainting + CodeFormer).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/data/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


# ==================== HELPERS ====================
def _sanitize_filename(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw.strip())
    return cleaned[:64] or uuid.uuid4().hex[:12]


async def _read_and_validate_image(upload: UploadFile, field_label: str = "image") -> tuple[bytes, str]:
    filename = upload.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (upload.content_type or "").lower()

    if ext not in ALLOWED_EXTS and content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_label} format. Only JPG and PNG images are accepted.",
        )

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded {field_label} file is empty.")
    if len(data) > MAX_SIZE_BYTES:
        mb = len(data) / (1024 * 1024)
        raise HTTPException(
            status_code=400,
            detail=f"{field_label.capitalize()} is too large ({mb:.2f} MB). Maximum allowed size is {UPLOAD_CFG.get('max_size_mb', 5)} MB.",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ("JPEG", "PNG"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid {field_label} content ({fmt or 'unknown'}). Only JPG and PNG are accepted.",
                )
            save_ext = ".png" if fmt == "PNG" else ".jpg"
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode {field_label}. Please upload a valid JPG or PNG image.",
        ) from exc

    return data, save_ext


def _to_public_url(rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    return "/" + rel_path.replace("\\", "/").lstrip("/")


def _placeholder_svg_data_url(name: str, person_id: str) -> str:
    initials = "".join(part[0] for part in name.split() if part)[:2].upper() or "ID"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="270" viewBox="0 0 360 270">'
        f'<rect width="360" height="270" fill="#0f181e"/>'
        f'<circle cx="180" cy="108" r="40" fill="#14b8a6" fill-opacity="0.16" stroke="#14b8a6" stroke-opacity="0.45" stroke-width="2"/>'
        f'<path d="M108 228c8-40 34-62 72-62s64 22 72 62" fill="#14b8a6" fill-opacity="0.12" stroke="#14b8a6" stroke-opacity="0.35" stroke-width="2"/>'
        f'<text x="180" y="117" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="28" font-weight="700" fill="#e6f0f3">{initials}</text>'
        f'<text x="180" y="250" text-anchor="middle" font-family="Consolas, monospace" font-size="11" fill="#6f8996">{person_id}</text>'
        f'</svg>'
    )
    return "data:image/svg+xml;charset=UTF-8," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _serialize_person(person: Dict[str, Any]) -> Dict[str, Any]:
    image_path = person["image_path"]
    photo_url = image_path if image_path.startswith("data:") else _to_public_url(image_path)
    return {
        "id": person["id"],
        "name": person["name"],
        "age": person["age"],
        "gender": person["gender"],
        "photo": photo_url,
        "has_embedding": person["has_embedding"],
        "embedding_model": person["embedding_model"],
        "created_at": person["created_at"],
    }


def _load_mask_array(mask_path: str | None) -> np.ndarray | None:
    if not mask_path:
        return None
    abs_path = BASE_DIR / mask_path
    if not abs_path.exists():
        return None
    rgba = cv2.imread(str(abs_path), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        return None
    if rgba.ndim == 3 and rgba.shape[2] == 4:
        return rgba[:, :, 3]
    if rgba.ndim == 3:
        return cv2.cvtColor(rgba, cv2.COLOR_BGR2GRAY)
    return rgba


# ==================== BACKGROUND JOB ====================
def _run_reconstruction_job(
    case_id: str,
    original_rel_path: str,
    mask_rel_path: str | None,
    fidelity_w: float,
) -> None:
    """
    Phase 2 background reconstruction job:
    - DEMO_MODE=True: explicit passthrough (keeps original unchanged).
    - DEMO_MODE=False: runs SD 1.5 inpainting (3 guesses) + optional CodeFormer
      cleanup with adjustable fidelity w, strictly keeping unmasked pixels from
      the original image.
    """
    try:
        DB.update_case(case_id, progress=15, progress_step="Validating image & mask layer")
        orig_abs = BASE_DIR / original_rel_path
        case_dir = orig_abs.parent

        if DEMO_MODE:
            DB.update_case(case_id, progress=60, progress_step="Demo mode: no reconstruction running (passthrough)")
            recon_abs = case_dir / f"reconstructed_demo{orig_abs.suffix}"
            recon_abs.write_bytes(orig_abs.read_bytes())
            recon_rel = str(recon_abs.relative_to(BASE_DIR)).replace("\\", "/")

            DB.update_case(
                case_id,
                reconstructed_image_path=recon_rel,
                guesses_json=[recon_rel],
                status="Ready to Match",
                progress=100,
                progress_step="Demo mode: no reconstruction is running. Match ranks by original score only.",
                mode="DEMO_MODE",
            )
            return

        if not SD15_INPAINT.is_loaded:
            DB.update_case(
                case_id,
                status="Error",
                progress=100,
                progress_step=f"SD 1.5 Inpainting not loaded: {SD15_INPAINT.last_error}",
                mode="UNAVAILABLE",
            )
            return

        orig_pil = Image.open(orig_abs).convert("RGB")
        orig_rgb = np.array(orig_pil)
        mask_arr = _load_mask_array(mask_rel_path)
        if mask_arr is None or int((mask_arr > 127).sum()) == 0:
            DB.update_case(
                case_id,
                status="Error",
                progress=100,
                progress_step="No damaged region was painted on the mask canvas.",
                mode="FULL_PIPELINE",
            )
            return

        DB.update_case(
            case_id,
            progress=35,
            progress_step=f"Running Stable Diffusion 1.5 inpainting ({NUM_GUESSES} guesses)...",
        )
        raw_guesses = SD15_INPAINT.generate_guesses(
            orig_pil,
            mask_arr,
            num_guesses=NUM_GUESSES,
            prompt=str(
                RECON_CFG.get(
                    "prompt",
                    "natural color photograph of a person's face, realistic skin tones, matching lighting, symmetrical features, sharp DSLR portrait, true color",
                )
            ),
            negative_prompt=str(
                RECON_CFG.get(
                    "negative_prompt",
                    "black and white, monochrome, grayscale, sketch, drawing, cartoon, illustration, painting, deformed, distorted, asymmetric, mismatched skin tone, seam, blurry, low quality",
                )
            ),
            num_inference_steps=int(RECON_CFG.get("num_inference_steps", 25)),
            guidance_scale=float(RECON_CFG.get("guidance_scale", 6.5)),
            strength=float(RECON_CFG.get("strength", 0.65)),
            init_with_mirror=bool(RECON_CFG.get("init_with_mirror", True)),
            apply_color_match=bool(RECON_CFG.get("apply_color_match", True)),
            feather_px=int(RECON_CFG.get("feather_px", 4)),
        )

        final_rels: List[str] = []
        use_codeformer = CODEFORMER.is_loaded
        DB.update_case(
            case_id,
            progress=75,
            progress_step=(
                f"Applying CodeFormer cleanup (w={fidelity_w:.2f}) and blending unmasked pixels..."
                if use_codeformer
                else "Blending unmasked original pixels (CodeFormer unavailable, skipped)..."
            ),
        )

        for idx, guess_img in enumerate(raw_guesses, start=1):
            final_img = guess_img
            if use_codeformer:
                final_img = CODEFORMER.restore(
                    guess_img,
                    original_rgb=orig_rgb,
                    mask_gray=mask_arr,
                    fidelity_w=fidelity_w,
                )
            out_path = case_dir / f"guess_{idx}.png"
            final_img.save(out_path, format="PNG")
            final_rels.append(str(out_path.relative_to(BASE_DIR)).replace("\\", "/"))

        DB.update_case(
            case_id,
            reconstructed_image_path=final_rels[0],
            guesses_json=final_rels,
            status="Ready to Match",
            progress=100,
            progress_step=(
                f"Completed ({len(final_rels)} guesses via SD 1.5"
                + (" + CodeFormer" if use_codeformer else "")
                + ")"
            ),
            mode="PHASE2_SD15_CODEFORMER" if use_codeformer else "PHASE2_SD15_ONLY",
        )
    except Exception as exc:
        DB.update_case(
            case_id,
            status="Error",
            progress=100,
            progress_step=f"Reconstruction failed: {exc}",
        )


# ==================== ENDPOINTS ====================
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "phase": 2,
        "demo_mode": DEMO_MODE,
        "device": DEVICE,
        "matching_threshold": MATCH_THRESHOLD,
        "matching_threshold_percent": round(MATCH_THRESHOLD * 100.0, 2),
        "num_guesses": NUM_GUESSES,
        "default_fidelity_w": DEFAULT_FIDELITY_W,
        "models": {
            "adaface": ADAFACE.status(),
            "sd15_inpainting": SD15_INPAINT.status(),
            "codeformer": CODEFORMER.status(),
        },
        "disclaimer": DISCLAIMER,
    }


@app.get("/people")
def get_people(q: str = Query(default="")) -> List[Dict[str, Any]]:
    rows = DB.list_people(query=q, include_embedding=False)
    return [_serialize_person(r) for r in rows]


@app.post("/people", status_code=201)
async def add_person(
    name: str = Form(...),
    id: str = Form(...),
    age: int = Form(...),
    gender: str = Form(...),
    photo: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    clean_id = id.strip()
    clean_name = name.strip()
    clean_gender = gender.strip()

    if not clean_id or not clean_name or not clean_gender:
        raise HTTPException(status_code=400, detail="Name, person ID, and gender are required.")
    if age < 0 or age > 120:
        raise HTTPException(status_code=400, detail="Age must be between 0 and 120.")
    if DB.get_person(clean_id) is not None:
        raise HTTPException(status_code=409, detail=f"Person ID '{clean_id}' already exists.")

    embedding: np.ndarray | None = None
    embedding_model: str | None = None
    alignment_method: str | None = None
    low_confidence_alignment = False

    if photo is not None and photo.filename:
        img_bytes, ext = await _read_and_validate_image(photo, field_label="photo")
        safe_name = _sanitize_filename(clean_id)
        save_path = PEOPLE_DIR / f"{safe_name}_{uuid.uuid4().hex[:6]}{ext}"
        save_path.write_bytes(img_bytes)
        rel_path = str(save_path.relative_to(BASE_DIR)).replace("\\", "/")

        if ADAFACE.is_loaded:
            try:
                embedding, alignment_method, low_confidence_alignment = ADAFACE.extract_embedding_with_meta(save_path)
                embedding_model = ADAFACE.repo_id
            except ModelUnavailableError:
                embedding = None
    else:
        rel_path = _placeholder_svg_data_url(clean_name, clean_id)

    record = DB.add_person(
        person_id=clean_id,
        name=clean_name,
        age=age,
        gender=clean_gender,
        image_path=rel_path,
        embedding=embedding,
        embedding_model=embedding_model,
    )
    result = _serialize_person(record)
    if alignment_method:
        result["alignment_method"] = alignment_method
    if low_confidence_alignment:
        result["alignment_warning"] = (
            f"low-confidence alignment ({alignment_method}): 5-point landmarks not detected."
        )
    if not ADAFACE.is_loaded:
        result["warning"] = ADAFACE.last_error
    return result


@app.delete("/people/{person_id}")
def delete_person(person_id: str) -> Dict[str, Any]:
    deleted = DB.delete_person(person_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Person '{person_id}' not found.")

    img_path = deleted["image_path"]
    if img_path and not img_path.startswith("data:"):
        abs_path = BASE_DIR / img_path
        if abs_path.exists() and abs_path.is_file():
            abs_path.unlink(missing_ok=True)

    return {"deleted": True, "id": person_id}


@app.post("/reconstruct", status_code=202)
async def reconstruct(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    mask: Optional[UploadFile] = File(default=None),
    fidelity_w: float = Form(default=DEFAULT_FIDELITY_W),
) -> Dict[str, Any]:
    img_bytes, img_ext = await _read_and_validate_image(image, field_label="image")

    case_id = DB.next_case_id()
    case_dir = CASES_DIR / _sanitize_filename(case_id)
    case_dir.mkdir(parents=True, exist_ok=True)

    orig_path = case_dir / f"original{img_ext}"
    orig_path.write_bytes(img_bytes)
    orig_rel = str(orig_path.relative_to(BASE_DIR)).replace("\\", "/")

    mask_rel: str | None = None
    if mask is not None and mask.filename:
        mask_bytes, mask_ext = await _read_and_validate_image(mask, field_label="mask")
        mask_path = case_dir / f"mask{mask_ext}"
        mask_path.write_bytes(mask_bytes)
        mask_rel = str(mask_path.relative_to(BASE_DIR)).replace("\\", "/")

    DB.create_case(
        case_id=case_id,
        original_image_path=orig_rel,
        mask_image_path=mask_rel,
        mode="DEMO_MODE" if DEMO_MODE else "PHASE2_PIPELINE",
    )

    background_tasks.add_task(_run_reconstruction_job, case_id, orig_rel, mask_rel, fidelity_w)

    return {
        "case_id": case_id,
        "status": "Processing",
        "progress": 0,
        "progress_step": "Queued",
        "mode": "DEMO_MODE" if DEMO_MODE else "PHASE2_PIPELINE",
        "fidelity_w": fidelity_w,
        "label": "AI-generated estimate",
        "disclaimer": DISCLAIMER,
    }


@app.get("/reconstruct/{case_id}")
def get_reconstruct_status(case_id: str) -> Dict[str, Any]:
    case = DB.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    guesses_urls = [_to_public_url(g) for g in case["guesses"]]
    return {
        "case_id": case["case_id"],
        "status": case["status"],
        "progress": case["progress"],
        "progress_step": case["progress_step"],
        "mode": "Demo mode" if case["mode"] == "DEMO_MODE" else case["mode"],
        "label": "AI-generated estimate",
        "original_image": _to_public_url(case["original_image_path"]),
        "reconstructed_image": _to_public_url(case["reconstructed_image_path"]),
        "guesses": guesses_urls,
        "disclaimer": DISCLAIMER,
    }


class MatchRequest(BaseModel):
    case_id: str


@app.post("/match")
def match_case(payload: MatchRequest) -> Dict[str, Any]:
    case = DB.get_case(payload.case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case '{payload.case_id}' not found.")

    if not ADAFACE.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "AdaFace model is not loaded. Real similarity scores cannot be computed without pretrained weights. "
                f"Reason: {ADAFACE.last_error}"
            ),
        )

    people = DB.list_people(include_embedding=True)
    if not people:
        return {
            "case_id": case["case_id"],
            "candidates": [],
            "best_score": 0,
            "threshold": round(MATCH_THRESHOLD * 100.0, 2),
            "reliable": False,
            "message": "No reliable match",
            "low_confidence_alignment": False,
            "alignment_warnings": [],
            "disclaimer": DISCLAIMER,
        }

    is_demo_case = DEMO_MODE or case["mode"] == "DEMO_MODE"
    alignment_warnings: List[str] = []

    # Compute embedding for undamaged regions of original photo
    orig_abs = BASE_DIR / case["original_image_path"]
    mask_arr = _load_mask_array(case["mask_image_path"])
    orig_embedding, orig_method, orig_low_conf = ADAFACE.extract_embedding_with_meta(orig_abs, mask=mask_arr)
    if orig_low_conf:
        alignment_warnings.append(
            f"low-confidence alignment on original unmasked photo ({orig_method})"
        )

    # Compute embedding for every reconstructed guess (skip in demo mode: no reconstruction ran)
    guess_embeddings: List[np.ndarray] = []
    if not is_demo_case:
        guess_paths = case["guesses"] or (
            [case["reconstructed_image_path"]] if case["reconstructed_image_path"] else []
        )
        for idx, rel in enumerate(guess_paths, start=1):
            abs_p = BASE_DIR / rel
            if abs_p.exists():
                vec, method, low_conf = ADAFACE.extract_embedding_with_meta(abs_p)
                guess_embeddings.append(vec)
                if low_conf:
                    alignment_warnings.append(
                        f"low-confidence alignment on guess #{idx} ({method})"
                    )

    threshold_pct = round(MATCH_THRESHOLD * 100.0, 2)
    results: List[Dict[str, Any]] = []
    for person in people:
        p_emb = person["embedding"]
        if p_emb is None:
            if person["image_path"] and not person["image_path"].startswith("data:"):
                p_abs = BASE_DIR / person["image_path"]
                if p_abs.exists():
                    p_emb = ADAFACE.extract_embedding(p_abs)
            if p_emb is None:
                continue

        orig_cos = cosine_similarity(orig_embedding, p_emb)
        score_orig = similarity_to_percent(orig_cos)

        if is_demo_case:
            score_recon = None
            ranking_score = score_orig
        else:
            best_guess_cos = max(cosine_similarity(g, p_emb) for g in guess_embeddings) if guess_embeddings else 0.0
            score_recon = similarity_to_percent(best_guess_cos)
            ranking_score = combine_scores(score_orig, score_recon)

        low_conf_label = "Low confidence - needs DNA confirmation" if ranking_score < threshold_pct else None

        results.append(
            {
                "id": person["id"],
                "name": person["name"],
                "age": person["age"],
                "gender": person["gender"],
                "photo": person["image_path"]
                if person["image_path"].startswith("data:")
                else _to_public_url(person["image_path"]),
                "score": ranking_score,
                "score_combined": None if is_demo_case else ranking_score,
                "score_reconstructed": score_recon,
                "score_original": score_orig,
                "confidence_label": low_conf_label,
            }
        )

    results.sort(key=lambda item: (item["score"], item["score_original"]), reverse=True)
    top_candidates = results[:TOP_K]
    best_score = top_candidates[0]["score"] if top_candidates else 0.0
    reliable = best_score >= threshold_pct

    if top_candidates:
        top = top_candidates[0]
        # Every new matched case stays "Pending DNA" regardless of score;
        # "Confirmed" and "Rejected" must be set manually by a user on History.
        DB.update_case(
            case["case_id"],
            status="Pending DNA",
            top_candidate=f"{top['name']} ({top['id']})",
            top_score=best_score,
            top_score_reconstructed=top["score_reconstructed"],
            top_score_original=top["score_original"],
        )

    return {
        "case_id": case["case_id"],
        "demo_mode": is_demo_case,
        "ranking_method": "original_only" if is_demo_case else "combined_0.5_orig_0.5_recon",
        "notice": (
            "Demo mode: no reconstruction is running. Candidates are ranked by the original photo score only."
            if is_demo_case
            else None
        ),
        "candidates": top_candidates,
        "best_score": best_score,
        "threshold": threshold_pct,
        "reliable": reliable,
        "message": None if reliable else "Low confidence - needs DNA confirmation",
        "low_confidence_alignment": len(alignment_warnings) > 0,
        "alignment_warnings": alignment_warnings,
        "disclaimer": DISCLAIMER,
    }


class CaseStatusUpdate(BaseModel):
    status: str


ALLOWED_MANUAL_STATUSES = {"Pending DNA", "Confirmed", "Rejected"}


@app.patch("/history/{case_id}/status")
def update_case_status(case_id: str, payload: CaseStatusUpdate) -> Dict[str, Any]:
    if payload.status not in ALLOWED_MANUAL_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{payload.status}'. Must be one of: Pending DNA, Confirmed, Rejected.",
        )
    case = DB.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    updated = DB.update_case(case_id, status=payload.status)
    return {
        "case_id": updated["case_id"],
        "status": updated["status"],
        "updated_at": updated["updated_at"],
    }


@app.get("/history")
def get_history() -> List[Dict[str, Any]]:
    rows = DB.list_history()
    return [
        {
            "case_id": r["case_id"],
            "date": r["date"],
            "top_candidate": r["top_candidate"],
            "score": r["top_score"],
            "score_reconstructed": r["top_score_reconstructed"],
            "score_original": r["top_score_original"],
            "status": r["status"],
            "mode": r["mode"],
        }
        for r in rows
    ]


# ==================== STATIC FRONTEND ====================
@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/{filename}")
def serve_frontend_asset(filename: str) -> FileResponse:
    allowed_assets = {"style.css", "app.js", "api.js", "index.html"}
    if filename not in allowed_assets:
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(BASE_DIR / filename)
