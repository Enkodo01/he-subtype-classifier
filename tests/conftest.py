"""pytest fixtures: synthetic image/mask/label datasets.

Real histopathology data is private. The fixtures here generate plausible
inputs (RGB images, binary masks with a rectangular foreground region,
matching label CSV) so the dataset code can be exercised end-to-end in CI.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

CLASSES = ["Luminal A", "Luminal B", "HER2(+)", "Triple negative"]


def _make_image(size: tuple[int, int], seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_mask(size: tuple[int, int], bbox: tuple[int, int, int, int]) -> Image.Image:
    """Binary mask (mode L) with a rectangular foreground region."""
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    left, top, right, bottom = bbox
    arr[top:bottom, left:right] = 255
    return Image.fromarray(arr, mode="L")


@pytest.fixture
def synthetic_dataset(tmp_path: Path):
    """A directory of img_*.png + mask_*.png and a labels CSV.

    Mask is a centered rectangle so tests can assert on the bbox crop and
    on patch-sample placement. Includes one orphan row (label without
    image) to exercise the "drop missing files" branch.
    """
    img_dir = tmp_path / "data"
    img_dir.mkdir()

    n = 6
    img_size = (300, 240)        # (width, height)
    fg_bbox = (50, 40, 250, 200)  # (left, top, right, bottom) - 200×160

    for i in range(n):
        name = f"img_{i:04d}.png"
        _make_image(img_size, seed=i).save(img_dir / name)
        _make_mask(img_size, fg_bbox).save(img_dir / f"mask_{i:04d}.png")

    labels_path = tmp_path / "labels.csv"
    with open(labels_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "label"])
        for i in range(n):
            w.writerow([f"img_{i:04d}.png", CLASSES[i % 4]])
        # One orphan row, no matching image - the dataset must drop it.
        w.writerow(["img_9999.png", "Luminal A"])

    return {
        "img_dir": str(img_dir),
        "labels": str(labels_path),
        "n_real": n,
        "img_size": img_size,
        "fg_bbox": fg_bbox,
    }
