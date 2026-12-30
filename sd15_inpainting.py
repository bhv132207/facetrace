"""
Stable Diffusion 1.5 Inpainting wrapper (Phase 2 — color & identity fixes).

Official repository & pretrained weights:
- Hugging Face: https://huggingface.co/runwayml/stable-diffusion-inpainting
- Library: diffusers (StableDiffusionInpaintPipeline)

Root-cause fixes applied for half-face / forensic reconstruction:
1. Natural COLOR photography prompt (removed "forensic" which triggered B&W sketches).
2. Pre-initializes the masked region with a horizontally mirrored copy of the
   visible half so SD 1.5 starts with the person's skin tone, lighting, and geometry
   instead of a flat dark gray block.
3. Aspect-ratio preserving square padding before resizing to 512x512 (no face squashing).
4. Configurable `strength` (default 0.65) so SD 1.5 preserves initialized structure.
5. LAB-space color matching to align generated brightness & skin tone with the real half.
6. Strictly preserves unmasked pixels from the original image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from .base import BaseModelWrapper, ModelUnavailableError


def composite_unmasked_original(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask_gray: np.ndarray,
    feather_px: int = 0,
) -> np.ndarray:
    """
    Strictly preserve unmasked pixels from the original image.
    Where mask_gray > 127 (damaged area), take pixels from generated_rgb.
    If feather_px > 0, softly feathers INSIDE the masked border so there is no
    hard artificial seam while leaving all unmasked pixels 100% identical.
    """
    h, w = original_rgb.shape[:2]
    if generated_rgb.shape[:2] != (h, w):
        generated_rgb = cv2.resize(generated_rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    damaged = mask_gray > 127
    if feather_px <= 0:
        out = original_rgb.copy()
        out[damaged] = generated_rgb[damaged]
        return out

    # Compute inward distance inside the mask so unmasked pixels have alpha == 0.0 strictly
    mask_u8 = damaged.astype(np.uint8)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    alpha = np.clip(dist / float(feather_px), 0.0, 1.0)[..., None]

    blended = original_rgb.astype(np.float32) * (1.0 - alpha) + generated_rgb.astype(np.float32) * alpha
    out = np.clip(blended, 0, 255).astype(np.uint8)
    # Guarantee unmasked pixels remain bit-for-bit identical
    out[~damaged] = original_rgb[~damaged]
    return out


def mirror_visible_half(original_rgb: np.ndarray, mask_gray: np.ndarray, feather_px: int = 4) -> np.ndarray:
    """
    Simple deterministic baseline & SD 1.5 initializer:
    Horizontally flip the image and copy visible pixels into the masked region.
    If the masked region is on the right half, copies mirrored left half (and vice versa).
    Strictly preserves all unmasked original pixels.
    """
    h, w = original_rgb.shape[:2]
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    flipped = cv2.flip(original_rgb, 1)
    return composite_unmasked_original(original_rgb, flipped, mask_gray, feather_px=feather_px)


def match_color_lab(
    generated_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    mask_gray: np.ndarray,
) -> np.ndarray:
    """
    Match mean & std of generated masked pixels to the visible unmasked pixels
    in CIE LAB space so the generated half matches the real half's color,
    skin tone, and brightness (prevents grayscale/desaturated patches).
    """
    h, w = reference_rgb.shape[:2]
    if generated_rgb.shape[:2] != (h, w):
        generated_rgb = cv2.resize(generated_rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    damaged = mask_gray > 127
    visible = ~damaged
    if int(damaged.sum()) < 10 or int(visible.sum()) < 10:
        return generated_rgb

    gen_lab = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_lab = gen_lab.copy()
    for ch in range(3):
        ref_vals = ref_lab[:, :, ch][visible]
        gen_vals = gen_lab[:, :, ch][damaged]
        ref_mean, ref_std = float(ref_vals.mean()), float(ref_vals.std())
        gen_mean, gen_std = float(gen_vals.mean()), float(gen_vals.std())
        if gen_std < 1e-3:
            # Generated channel is flat/grayscale — shift toward reference stats
            out_lab[:, :, ch][damaged] = ref_mean
        else:
            # Gently cap scale factor to avoid extreme color amplification
            scale = np.clip(ref_std / gen_std, 0.6, 1.6)
            out_lab[:, :, ch][damaged] = (gen_vals - gen_mean) * scale + ref_mean

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def pad_to_square(rgb: np.ndarray, pad_mode: str = "reflect") -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Pad an HxWxC (or HxW) image symmetrically to a square. Returns (padded, (top, bottom, left, right))."""
    h, w = rgb.shape[:2]
    if h == w:
        return rgb, (0, 0, 0, 0)
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    border = cv2.BORDER_REFLECT_101 if pad_mode == "reflect" else cv2.BORDER_CONSTANT
    padded = cv2.copyMakeBorder(rgb, top, bottom, left, right, border, value=0)
    return padded, (top, bottom, left, right)


def unpad_from_square(rgb: np.ndarray, padding: tuple[int, int, int, int], orig_hw: tuple[int, int]) -> np.ndarray:
    top, bottom, left, right = padding
    h, w = rgb.shape[:2]
    y2 = h - bottom if bottom > 0 else h
    x2 = w - right if right > 0 else w
    cropped = rgb[top:y2, left:x2]
    orig_h, orig_w = orig_hw
    if cropped.shape[:2] != (orig_h, orig_w):
        cropped = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    return cropped


class SD15InpaintingModel(BaseModelWrapper):
    """Stable Diffusion 1.5 Inpainting wrapper using official diffusers pipeline."""

    name = "sd15_inpainting"

    def __init__(self, config: Dict[str, Any] | None = None, device: str = "cpu") -> None:
        super().__init__(config=config, device=device)
        self.repo_id: str = self.config.get("repo_id", "runwayml/stable-diffusion-inpainting")
        self.weights_dir: Path = Path(self.config.get("weights_dir", "weights/sd15_inpainting"))
        self.pipe = None

    def load(self) -> None:
        if not self.enabled:
            self.last_error = "Disabled in config.yaml"
            return
        if self.is_loaded and self.pipe is not None:
            return

        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
        except ImportError as exc:
            self.last_error = (
                f"Missing dependency for SD 1.5 Inpainting ({exc.name}). "
                "Install with: pip install diffusers accelerate"
            )
            self.is_loaded = False
            return

        source = str(self.weights_dir) if (self.weights_dir / "model_index.json").exists() else self.repo_id
        if source == self.repo_id and self.device == "cpu":
            self.last_error = (
                f"SD 1.5 inpainting weights not found locally at '{self.weights_dir}'. "
                "On GPU/Colab run: python scripts/download_models.py --phase 2"
            )
            self.is_loaded = False
            return

        try:
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            kwargs: Dict[str, Any] = {"dtype": dtype, "safety_checker": None}
            if self.device == "cuda":
                kwargs["variant"] = "fp16"

            try:
                pipe = StableDiffusionInpaintPipeline.from_pretrained(source, **kwargs)
            except TypeError:
                # Older diffusers versions still expect torch_dtype
                kwargs["torch_dtype"] = kwargs.pop("dtype")
                pipe = StableDiffusionInpaintPipeline.from_pretrained(source, **kwargs)
            except Exception:
                kwargs.pop("variant", None)
                try:
                    pipe = StableDiffusionInpaintPipeline.from_pretrained(source, **kwargs)
                except TypeError:
                    kwargs["torch_dtype"] = kwargs.pop("dtype")
                    pipe = StableDiffusionInpaintPipeline.from_pretrained(source, **kwargs)

            pipe = pipe.to(self.device)
            if self.device == "cuda" and hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()

            self.pipe = pipe
            self.is_loaded = True
            self.last_error = None
        except Exception as exc:
            self.pipe = None
            self.is_loaded = False
            self.last_error = f"Failed to load SD 1.5 Inpainting from '{source}': {exc}"

    def generate_guesses(
        self,
        image_input: str | Path | Image.Image,
        mask_gray: np.ndarray,
        *,
        num_guesses: int = 3,
        prompt: str = (
            "natural color photograph of a person's face, realistic skin tones, "
            "matching lighting, symmetrical features, sharp DSLR portrait, true color"
        ),
        negative_prompt: str = (
            "black and white, monochrome, grayscale, sketch, drawing, cartoon, "
            "illustration, painting, deformed, distorted, asymmetric, mismatched skin tone, "
            "seam, blurry, low quality"
        ),
        num_inference_steps: int = 30,
        guidance_scale: float = 6.5,
        strength: float = 0.65,
        init_with_mirror: bool = True,
        apply_color_match: bool = True,
        feather_px: int = 4,
        base_seed: int = 42,
    ) -> List[Image.Image]:
        """Generate `num_guesses` color-matched inpainted faces, preserving unmasked pixels."""
        if not self.is_loaded or self.pipe is None:
            raise ModelUnavailableError(self.last_error or "SD 1.5 Inpainting model is not loaded.")

        import torch

        orig_pil = (
            Image.open(image_input).convert("RGB")
            if isinstance(image_input, (str, Path))
            else image_input.convert("RGB")
        )
        orig_rgb = np.array(orig_pil)
        orig_h, orig_w = orig_rgb.shape[:2]

        mask_resized = mask_gray
        if mask_resized.shape[:2] != (orig_h, orig_w):
            mask_resized = cv2.resize(mask_resized, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        mask_bin = ((mask_resized > 127).astype(np.uint8)) * 255

        # Pre-initialize masked region with mirrored visible half so SD 1.5 sees
        # realistic skin tone, lighting, and face symmetry instead of a dark gray box.
        init_rgb = mirror_visible_half(orig_rgb, mask_bin, feather_px=2) if init_with_mirror else orig_rgb

        # Pad symmetrically to square BEFORE resizing to 512x512 (no aspect-ratio squashing)
        init_sq, padding = pad_to_square(init_rgb, pad_mode="reflect")
        mask_sq, _ = pad_to_square(mask_bin, pad_mode="constant")
        sq_h, sq_w = init_sq.shape[:2]

        sd_img = Image.fromarray(init_sq).resize((512, 512), Image.BICUBIC)
        sd_mask = Image.fromarray(mask_sq, mode="L").resize((512, 512), Image.NEAREST)

        # Slightly clamp strength to valid diffusers range
        eff_strength = float(np.clip(strength, 0.1, 1.0))

        results: List[Image.Image] = []
        for idx in range(max(1, num_guesses)):
            seed = int(base_seed + idx * 101)
            generator = torch.Generator(device=self.device).manual_seed(seed)

            out = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=sd_img,
                mask_image=sd_mask,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=eff_strength,
                generator=generator,
            ).images[0]

            # Resize back to square size, remove padding to exact original (h, w)
            gen_sq = np.array(out.resize((sq_w, sq_h), Image.BICUBIC))
            gen_rgb = unpad_from_square(gen_sq, padding, (orig_h, orig_w))

            # Match color / skin tone / brightness of generated region to visible real half
            if apply_color_match:
                gen_rgb = match_color_lab(gen_rgb, orig_rgb, mask_bin)

            # Strictly preserve unmasked original pixels (optional soft inner feather)
            blended_rgb = composite_unmasked_original(orig_rgb, gen_rgb, mask_bin, feather_px=feather_px)
            results.append(Image.fromarray(blended_rgb))

        return results

    def predict(self, *args: Any, **kwargs: Any) -> List[Image.Image]:
        return self.generate_guesses(*args, **kwargs)

    def status(self) -> Dict[str, Any]:
        info = super().status()
        info.update(
            {
                "repo_id": self.repo_id,
                "weights_dir": str(self.weights_dir),
                "weights_present": (self.weights_dir / "model_index.json").exists(),
            }
        )
        return info
