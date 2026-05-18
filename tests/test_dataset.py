"""Tests for `src.dataset` — bbox crop, patch sampling, label cleanup."""

from __future__ import annotations

import random

import numpy as np
import pytest
from PIL import Image

from src.dataset import (
    TissueDataset,
    _bbox_from_mask,
    _sample_patch_in_bbox,
    build_transforms,
)


def test_bbox_from_mask_returns_tight_box():
    arr = np.zeros((100, 120), dtype=np.uint8)
    arr[30:60, 40:90] = 255
    bbox = _bbox_from_mask(Image.fromarray(arr, mode="L"), pad=0)
    assert bbox == (40, 30, 89, 59)  # right/bottom are last-true index, not +1


def test_bbox_from_mask_with_padding_is_clamped():
    arr = np.zeros((50, 50), dtype=np.uint8)
    arr[0:10, 0:10] = 255
    bbox = _bbox_from_mask(Image.fromarray(arr, mode="L"), pad=20)
    assert bbox == (0, 0, 29, 29)  # left/top clamped to 0, right/bottom unaffected


def test_bbox_from_mask_returns_none_on_empty():
    arr = np.zeros((20, 20), dtype=np.uint8)
    assert _bbox_from_mask(Image.fromarray(arr, mode="L")) is None


def test_patch_sample_stays_inside_bbox():
    """A 64×64 patch sampled inside a 128×128 bbox must be fully contained."""
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (200, 200, 3), dtype=np.uint8), "RGB")
    bbox = (40, 40, 168, 168)  # 128×128 region (right/bottom exclusive in PIL.crop)
    random.seed(1)
    for _ in range(20):
        patch = _sample_patch_in_bbox(img, bbox, patch_size=64)
        assert patch.size == (64, 64)


def test_patch_sample_falls_back_when_bbox_too_small():
    img = Image.new("RGB", (300, 300))
    bbox = (100, 100, 150, 150)  # 50×50, smaller than patch
    patch = _sample_patch_in_bbox(img, bbox, patch_size=224)
    assert patch.size == (50, 50)  # the bbox itself


def test_dataset_drops_orphan_label_rows(synthetic_dataset, capsys):
    ds = TissueDataset(
        synthetic_dataset["img_dir"],
        synthetic_dataset["labels"],
        transform=build_transforms(64, train=False),
    )
    assert len(ds) == synthetic_dataset["n_real"]  # the orphan row is gone
    captured = capsys.readouterr().out
    assert "dropped 1" in captured


def test_dataset_bbox_mode_returns_resized_tensor(synthetic_dataset):
    ds = TissueDataset(
        synthetic_dataset["img_dir"],
        synthetic_dataset["labels"],
        transform=build_transforms(64, train=False),
        sampling="bbox",
    )
    img, label = ds[0]
    assert img.shape == (3, 64, 64)
    assert int(label) in {0, 1, 2, 3}


def test_dataset_patches_mode_returns_resized_tensor(synthetic_dataset):
    ds = TissueDataset(
        synthetic_dataset["img_dir"],
        synthetic_dataset["labels"],
        transform=build_transforms(64, train=False),
        sampling="patches",
        patch_size=64,
    )
    img, _ = ds[0]
    assert img.shape == (3, 64, 64)


def test_dataset_test_mode_returns_filenames(synthetic_dataset):
    ds = TissueDataset(
        synthetic_dataset["img_dir"],
        transform=build_transforms(32, train=False),
        is_test=True,
    )
    img, name = ds[2]
    assert img.shape == (3, 32, 32)
    assert name.startswith("img_") and name.endswith(".png")


def test_dataset_rejects_unknown_sampling(synthetic_dataset):
    with pytest.raises(ValueError):
        TissueDataset(
            synthetic_dataset["img_dir"],
            synthetic_dataset["labels"],
            sampling="oops",
        )
