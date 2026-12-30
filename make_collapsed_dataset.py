"""Make artificially 'collapsed' faces from the 100 clean query photos.
Run from the facetrace folder:  python make_collapsed_dataset.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT = BASE / "eval_collapsed"
# level: (area radius, crush strength, share of the area with lost texture)
LEVELS = {"mild": (0.22, 0.6, 0.0), "medium": (0.32, 1.0, 0.35), "severe": (0.42, 1.5, 0.55)}


def collapse(img, radius, strength, lost, rng):
    h, w = img.shape[:2]
    # random damage centre inside the face area
    cx, cy = rng.uniform(0.32, 0.68) * w, rng.uniform(0.32, 0.72) * h
    R = radius * w
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy)
    fall = np.clip(1 - r / R, 0, 1) ** 2
    # pinch features inwards and push them sideways/down
    shift_x = rng.uniform(-0.12, 0.12) * w * strength
    shift_y = rng.uniform(0.04, 0.14) * h * strength
    map_x = (x + dx * fall * strength + shift_x * fall).astype(np.float32)
    map_y = (y + dy * fall * strength - shift_y * fall).astype(np.float32)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    if lost > 0:  # blotchy loss of detail with uneven edges
        noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), w * 0.04)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)
        inside = (r < R * 0.85) & (noise > np.quantile(noise, 1 - lost))
        alpha = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 2)[..., None]
        fill = np.array([75, 55, 50], np.float32) + rng.normal(0, 18, (h, w, 3))
        out = np.clip(out * (1 - alpha) + fill * alpha, 0, 255).astype(np.uint8)

    mask = (r < R * 0.9).astype(np.uint8) * 255
    return out, mask


def main():
    source = json.loads((BASE / "eval_data_100" / "manifest.json").read_text(encoding="utf-8"))
    for level, (radius, strength, lost) in LEVELS.items():
        folder = OUT / level
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, person in enumerate(source["enrolled"]):
            rng = np.random.default_rng(1000 + i)  # same result on every run
            img = np.array(Image.open(BASE / person["clean_query"]).convert("RGB"))
            damaged, mask = collapse(img, radius, strength, lost, rng)
            Image.fromarray(damaged).save(folder / f"{person['id']}.png")
            rgba = np.zeros((*mask.shape, 4), np.uint8)
            rgba[mask > 0] = (20, 184, 166, 255)
            Image.fromarray(rgba).save(folder / f"{person['id']}_mask.png")
            rows.append({**person,
                         "damaged_image": f"eval_collapsed/{level}/{person['id']}.png",
                         "mask_image": f"eval_collapsed/{level}/{person['id']}_mask.png"})
        manifest = {**source, "damage_mode": f"collapsed_{level}", "enrolled": rows}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"{level}: {len(rows)} faces saved in {folder}")


if __name__ == "__main__":
    main()
