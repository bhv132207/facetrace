"""
CodeFormer face restoration wrapper (Phase 2).

Official repository & pretrained weights:
- GitHub: https://github.com/sczhou/CodeFormer
- Pretrained weights: codeformer.pth (from official GitHub release v0.1.0)

Adjustable fidelity parameter `w` (default 0.5; lower = more generation,
higher = closer to input). Always blends output so unmasked pixels remain
strictly from the original uploaded image.

Does NOT fabricate fake outputs if CodeFormer repo/weights are missing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

from .base import BaseModelWrapper, ModelUnavailableError
from .sd15_inpainting import (
    composite_unmasked_original,
    match_color_lab,
    pad_to_square,
    unpad_from_square,
)


class CodeFormerModel(BaseModelWrapper):
    """Official CodeFormer wrapper with adjustable fidelity `w`."""

    name = "codeformer"

    def __init__(self, config: Dict[str, Any] | None = None, device: str = "cpu") -> None:
        super().__init__(config=config, device=device)
        self.repo_dir: Path = Path(self.config.get("repo_dir", "weights/CodeFormer"))
        self.weights_path: Path = Path(
            self.config.get("weights_path", str(self.repo_dir / "weights" / "CodeFormer" / "codeformer.pth"))
        )
        self.default_w: float = float(self.config.get("fidelity_w", 0.5))
        self.net = None

    def load(self) -> None:
        if not self.enabled:
            self.last_error = "Disabled in config.yaml"
            return
        if self.is_loaded and self.net is not None:
            return

        if not self.repo_dir.exists():
            self.last_error = (
                f"CodeFormer repository not found at '{self.repo_dir}'. "
                "Clone official repo with: python scripts/download_models.py --phase 2"
            )
            self.is_loaded = False
            return

        if not self.weights_path.exists():
            self.last_error = (
                f"CodeFormer weights not found at '{self.weights_path}'. "
                "Download official weights with: python scripts/download_models.py --phase 2"
            )
            self.is_loaded = False
            return

        try:
            import torch

            abs_repo = str(self.repo_dir.resolve())
            if abs_repo not in sys.path:
                sys.path.insert(0, abs_repo)

            from basicsr.archs.codeformer_arch import CodeFormer  # type: ignore[import-not-found]

            net = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            ).to(self.device)

            checkpoint = torch.load(str(self.weights_path), map_location=self.device)
            state_dict = checkpoint.get("params_ema", checkpoint)
            net.load_state_dict(state_dict)
            net.eval()

            self.net = net
            self.is_loaded = True
            self.last_error = None
        except Exception as exc:
            self.net = None
            self.is_loaded = False
            self.last_error = f"Failed to load CodeFormer: {exc}"

    def restore(
        self,
        image_input: str | Path | Image.Image,
        *,
        original_rgb: np.ndarray | None = None,
        mask_gray: np.ndarray | None = None,
        fidelity_w: float | None = None,
    ) -> Image.Image:
        """
        Restore a generated face image using CodeFormer at fidelity `w`.
        If `original_rgb` and `mask_gray` are provided, strictly keeps unmasked
        pixels from `original_rgb`.
        """
        if not self.is_loaded or self.net is None:
            raise ModelUnavailableError(self.last_error or "CodeFormer model is not loaded.")

        import torch

        w_val = self.default_w if fidelity_w is None else max(0.0, min(1.0, float(fidelity_w)))
        pil_img = Image.open(image_input).convert("RGB") if isinstance(image_input, (str, Path)) else image_input.convert("RGB")
        rgb = np.array(pil_img)
        orig_h, orig_w = rgb.shape[:2]

        # Pad symmetrically to square BEFORE resizing to 512x512 (prevents aspect distortion)
        sq_rgb, padding = pad_to_square(rgb, pad_mode="reflect")
        sq_h, sq_w = sq_rgb.shape[:2]

        # CodeFormer operates at 512x512 in [-1, 1] RGB
        img_512 = cv2.resize(sq_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(img_512).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.net(tensor, w=w_val, adain=True)[0]

        restored_512 = output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        restored_512 = np.clip((restored_512 * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        restored_sq = cv2.resize(restored_512, (sq_w, sq_h), interpolation=cv2.INTER_CUBIC)
        restored_rgb = unpad_from_square(restored_sq, padding, (orig_h, orig_w))

        if original_rgb is not None and mask_gray is not None:
            restored_rgb = match_color_lab(restored_rgb, original_rgb, mask_gray)
            restored_rgb = composite_unmasked_original(original_rgb, restored_rgb, mask_gray, feather_px=4)

        return Image.fromarray(restored_rgb)

    def predict(self, *args: Any, **kwargs: Any) -> Image.Image:
        return self.restore(*args, **kwargs)

    def status(self) -> Dict[str, Any]:
        info = super().status()
        info.update(
            {
                "repo_dir": str(self.repo_dir),
                "weights_path": str(self.weights_path),
                "weights_present": self.weights_path.exists(),
                "default_fidelity_w": self.default_w,
            }
        )
        return info
