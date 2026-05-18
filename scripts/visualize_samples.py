"""Render a small grid of dataset samples to `docs/figures/`.

For each picked sample, three columns are drawn:
1. The original slide with the mask outline overlaid.
2. The deterministic mask-bbox crop (what `sampling=bbox` returns).
3. A random in-mask patch (what `sampling=patches` returns).

Helpful sanity check that the cropping does what I think it does, and a
data overview figure for the README.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

# Allow `python scripts/visualize_samples.py` from the repo root without
# requiring the caller to set PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import _bbox_from_mask, _sample_patch_in_bbox  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="dataset/train_data")
    p.add_argument("--out", default="docs/figures/samples.png")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _overlay_mask(image: Image.Image, mask: Image.Image) -> np.ndarray:
    """Red contour-ish overlay of the mask on top of `image`."""
    img = np.array(image.convert("RGB")).astype(np.float32)
    m = np.array(mask)
    if m.ndim == 3:
        m = m.any(axis=2)
    m = (m > 0).astype(np.float32)[..., None]
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    out = img * (1 - 0.5 * m) + red * 0.5 * m
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(f.name for f in data_dir.glob("img_*.png"))
    if not images:
        raise SystemExit(f"no img_*.png under {data_dir}")
    sample = random.sample(images, min(args.n, len(images)))

    fig, axes = plt.subplots(len(sample), 3, figsize=(10, 3.2 * len(sample)))
    if len(sample) == 1:
        axes = axes[None, :]

    for row, name in enumerate(sample):
        img = Image.open(data_dir / name).convert("RGB")
        mask = Image.open(data_dir / name.replace("img_", "mask_"))
        bbox = _bbox_from_mask(mask)

        axes[row, 0].imshow(_overlay_mask(img, mask))
        axes[row, 0].set_title(f"{name} — raw + mask")
        axes[row, 0].axis("off")

        if bbox is not None:
            axes[row, 1].imshow(np.array(img.crop(bbox)))
            axes[row, 1].set_title("sampling = bbox")
            axes[row, 1].axis("off")

            patch = _sample_patch_in_bbox(img, bbox, args.patch_size)
            axes[row, 2].imshow(np.array(patch))
            axes[row, 2].set_title(f"sampling = patches ({args.patch_size}px)")
            axes[row, 2].axis("off")

    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
