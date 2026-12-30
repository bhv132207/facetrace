"""
AdaFace embedding wrapper (Phase 1).

Official repositories & pretrained weights:
- GitHub (CVLFace): https://github.com/mk-minchul/CVLface
- GitHub (AdaFace): https://github.com/mk-minchul/AdaFace
- Hugging Face weights: https://huggingface.co/minchul/cvlface_adaface_ir50_ms1mv2

This wrapper does NOT generate fake embeddings. If required packages or
pretrained weights are missing, it records the exact reason in `last_error`
and raises `ModelUnavailableError` on inference.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from .base import BaseModelWrapper, ModelUnavailableError


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors, returned in [-1.0, 1.0]."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def similarity_to_percent(cos_sim: float) -> float:
    """Map cosine similarity [-1, 1] -> [0, 100] score clamped to 2 decimals."""
    # For face embeddings, negative cosine values correspond to unrelated faces.
    clamped = max(0.0, min(1.0, float(cos_sim)))
    return round(clamped * 100.0, 2)


def combine_scores(score_original: float, score_reconstructed: float) -> float:
    """Shared Phase 2 default ranking score: 0.5 * original + 0.5 * reconstructed."""
    return round(0.5 * (float(score_original) + float(score_reconstructed)), 2)


# Standard 5-point ArcFace/AdaFace reference landmarks for 112x112 alignment
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],  # right eye (viewer's left)
        [73.5318, 51.5014],  # left eye (viewer's right)
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # right mouth corner (viewer's left)
        [70.7299, 92.2041],  # left mouth corner (viewer's right)
    ],
    dtype=np.float32,
)


class AdaFaceModel(BaseModelWrapper):
    """AdaFace IR-50 / IR-101 wrapper using official Hugging Face CVLFace weights."""

    name = "adaface"

    def __init__(self, config: Dict[str, Any] | None = None, device: str = "cpu") -> None:
        super().__init__(config=config, device=device)
        self.repo_id: str = self.config.get("repo_id", "minchul/cvlface_adaface_ir50_ms1mv2")
        self.weights_dir: Path = Path(self.config.get("weights_dir", "weights/adaface_ir50_ms1mv2"))
        self.detector_path: Path = Path(
            self.config.get(
                "detector_path",
                str(self.weights_dir.parent / "face_detection_yunet_2023mar.onnx"),
            )
        )
        self.model = None
        self._face_cascade = None
        self._yunet_detector = None
        self.alignment_backend: str = "none"

    def load(self) -> None:
        if not self.enabled:
            self.last_error = "Disabled in config.yaml"
            return

        if self.is_loaded and self.model is not None:
            return

        # Verify torch and transformers are installed
        try:
            import torch  # noqa: F401
            from transformers import AutoModel  # noqa: F401
        except ImportError as exc:
            self.last_error = (
                f"Missing dependency for AdaFace ({exc.name}). "
                "Install with: pip install transformers huggingface_hub safetensors omegaconf"
            )
            self.is_loaded = False
            return

        # Check local weights folder first so startup doesn't unexpectedly stall offline
        required_config = self.weights_dir / "config.json"
        required_weights = self.weights_dir / "model.safetensors"
        if not required_config.exists() or not required_weights.exists():
            self.last_error = (
                f"Pretrained AdaFace weights not found in '{self.weights_dir}'. "
                f"Download with: python scripts/download_models.py --phase 1"
            )
            self.is_loaded = False
            return

        try:
            import torch
            from omegaconf import OmegaConf

            abs_dir = str(self.weights_dir.resolve())
            model_yaml = self.weights_dir / "pretrained_model" / "model.yaml"
            model_pt = self.weights_dir / "pretrained_model" / "model.pt"

            if not model_yaml.exists() or not model_pt.exists():
                raise FileNotFoundError(
                    f"Expected '{model_yaml}' and '{model_pt}'. "
                    "Re-run: python scripts/download_models.py --phase 1"
                )

            cwd = os.getcwd()
            os.chdir(abs_dir)
            sys.path.insert(0, abs_dir)

            # Isolate our project's `models` package from CVLFace's internal `models` package
            saved_models_modules = {
                k: v for k, v in list(sys.modules.items())
                if k == "models" or k.startswith("models.")
            }
            for k in saved_models_modules:
                sys.modules.pop(k, None)

            # PyTorch 2.16+ removed torch.jit.script, which fvcore.nn.focal_loss touches at import time
            patched_jit_script = False
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn, *args, **kwargs: fn
                patched_jit_script = True

            try:
                from models import get_model as cvlface_get_model

                model_conf = OmegaConf.load(str(model_yaml))
                model = cvlface_get_model(model_conf)
                model.load_state_dict_from_path(str(model_pt))
            finally:
                if patched_jit_script and hasattr(torch.jit, "script"):
                    delattr(torch.jit, "script")
                # Remove CVLFace's temporary `models` modules and restore ours
                for k in list(sys.modules.keys()):
                    if k == "models" or k.startswith("models."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_models_modules)
                os.chdir(cwd)
                if abs_dir in sys.path:
                    sys.path.remove(abs_dir)

            model = model.to(self.device)
            model.eval()
            self.model = model
            self.is_loaded = True
            self.last_error = None

            # Initialize YuNet 5-point detector if weights exist
            if self.detector_path.exists() and hasattr(cv2, "FaceDetectorYN"):
                self._yunet_detector = cv2.FaceDetectorYN.create(
                    str(self.detector_path),
                    "",
                    (320, 320),
                    score_threshold=0.6,
                    nms_threshold=0.3,
                    top_k=5,
                )
                self.alignment_backend = "yunet_5pt"
            else:
                self.alignment_backend = "haar_fallback"
        except Exception as exc:
            self.model = None
            self.is_loaded = False
            self.last_error = f"Failed to load AdaFace from '{self.weights_dir}': {exc}"

    def align_face_112(self, image_rgb: np.ndarray) -> tuple[np.ndarray, str]:
        """
        Detect primary face and align it to 112x112 using 5-point similarity transform.
        Returns (aligned_rgb_112, method) where method is one of:
        'yunet_5pt', 'haar_fallback', or 'center_crop'.
        """
        h, w = image_rgb.shape[:2]

        # Preferred: YuNet 5-point landmark alignment
        if self._yunet_detector is not None:
            bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            self._yunet_detector.setInputSize((w, h))
            _, faces = self._yunet_detector.detect(bgr)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: float(f[2] * f[3] * f[14]))
                src_pts = np.array(
                    [
                        [best[4], best[5]],    # right eye
                        [best[6], best[7]],    # left eye
                        [best[8], best[9]],    # nose tip
                        [best[10], best[11]],  # right mouth corner
                        [best[12], best[13]],  # left mouth corner
                    ],
                    dtype=np.float32,
                )
                M, _ = cv2.estimateAffinePartial2D(src_pts, ARCFACE_DST_112, method=cv2.LMEDS)
                if M is not None:
                    aligned = cv2.warpAffine(image_rgb, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                    return aligned, "yunet_5pt"

        # Fallback: OpenCV Haar cascade crop (low-confidence alignment, OpenCV < 5)
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            if self._face_cascade is None:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self._face_cascade = cv2.CascadeClassifier(cascade_path)

            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            faces_haar = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

            if len(faces_haar) > 0:
                x, y, fw, fh = max(faces_haar, key=lambda box: box[2] * box[3])
                pad = int(0.15 * max(fw, fh))
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + fw + pad)
                y2 = min(h, y + fh + pad)
                crop = image_rgb[y1:y2, x1:x2]
                return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), "haar_fallback"

        # Last resort: center square crop (low-confidence alignment)
        side = min(h, w)
        y1 = (h - side) // 2
        x1 = (w - side) // 2
        crop = image_rgb[y1 : y1 + side, x1 : x1 + side]
        return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), "center_crop"

    def _detect_and_crop(self, image_rgb: np.ndarray) -> np.ndarray:
        aligned, _ = self.align_face_112(image_rgb)
        return aligned

    def _preprocess(self, image_input: str | Path | Image.Image | np.ndarray, mask: np.ndarray | None = None):
        """Load image, optionally zero out masked pixels, and normalize for AdaFace."""
        import torch

        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input).convert("RGB")
            rgb = np.array(img)
        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
        else:
            rgb = np.asarray(image_input)
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            elif rgb.shape[2] == 4:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)

        if mask is not None:
            m = np.asarray(mask)
            if m.shape[:2] != rgb.shape[:2]:
                m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            # Neutralize painted damaged pixels so only undamaged regions contribute
            damaged = m > 127
            rgb = rgb.copy()
            rgb[damaged] = 127

        face_112, method = self.align_face_112(rgb)
        tensor = torch.from_numpy(face_112).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        return tensor.unsqueeze(0).to(self.device), method

    def extract_embedding_with_meta(
        self, image_input: str | Path | Image.Image | np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, str, bool]:
        """
        Extract an L2-normalized AdaFace embedding vector along with alignment metadata.
        Returns (embedding, alignment_method, low_confidence_alignment).
        """
        if not self.is_loaded or self.model is None:
            raise ModelUnavailableError(self.last_error or "AdaFace model is not loaded.")

        import torch

        inp, method = self._preprocess(image_input, mask=mask)
        with torch.no_grad():
            feat = self.model(inp)

        if isinstance(feat, (tuple, list)):
            feat = feat[0]

        vec = feat.detach().cpu().numpy().reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        low_confidence = method != "yunet_5pt"
        return vec, method, low_confidence

    def extract_embedding(
        self, image_input: str | Path | Image.Image | np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Extract an L2-normalized AdaFace embedding vector."""
        vec, _, _ = self.extract_embedding_with_meta(image_input, mask=mask)
        return vec

    def predict(
        self, image_input: str | Path | Image.Image | np.ndarray, mask: np.ndarray | None = None
    ) -> List[float]:
        return self.extract_embedding(image_input, mask=mask).tolist()

    def status(self) -> Dict[str, Any]:
        info = super().status()
        info.update(
            {
                "repo_id": self.repo_id,
                "weights_dir": str(self.weights_dir),
                "weights_present": (self.weights_dir / "model.safetensors").exists(),
                "alignment_backend": self.alignment_backend,
            }
        )
        return info
