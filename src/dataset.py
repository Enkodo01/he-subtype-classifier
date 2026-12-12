"""Dataset for the breast-cancer histopathology challenge.

Each sample is a slide patch (`img_XXXX.png`) paired with a foreground mask
(`mask_XXXX.png`) marking the cellular region. Two cropping strategies are
supported:

- `sampling="bbox"` - deterministic crop to the mask's bounding box (with
  a small padding), then resize to `image_size × image_size`. This is the
  baseline and is what we use for validation/test no matter how the model
  was trained.
- `sampling="patches"` - at training time, randomly crop an
  `image_size × image_size` window from inside the mask bbox at the
  *native* resolution. The model sees pixel-level cell features rather
  than a downsampled view of the whole region, and a slide is seen
  through a different window every epoch (effectively a foreground-aware
  augmentation). Falls back to the bbox crop when the bbox is smaller
  than `image_size`.

The "best of both worlds" is to train with patches and evaluate with the
deterministic bbox view, which is the recipe `train.py` exposes by default.
"""

import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .utils import LABEL_MAP

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _bbox_from_mask(mask: Image.Image, pad: int = 20) -> tuple[int, int, int, int] | None:
    """Tight (left, top, right, bottom) bbox around the mask foreground."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    rows = np.any(arr, axis=1)
    cols = np.any(arr, axis=0)
    if not rows.any() or not cols.any():
        return None
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = arr.shape[:2]
    return (
        max(0, cmin - pad),
        max(0, rmin - pad),
        min(w, cmax + pad),
        min(h, rmax + pad),
    )


def _sample_patch_in_bbox(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    patch_size: int,
) -> Image.Image:
    """Random `patch_size × patch_size` crop with top-left inside `bbox`.

    If the bbox is smaller than `patch_size` in either dimension we fall
    back to a center-aligned crop of the bbox itself; the caller is
    expected to resize the result. This keeps the dataset usable on the
    ~12% of slides whose mask bbox is below 224×224 without silently
    drifting outside the foreground region.
    """
    left, top, right, bottom = bbox
    bb_w = right - left
    bb_h = bottom - top
    if bb_w < patch_size or bb_h < patch_size:
        return image.crop(bbox)

    # Pick a random top-left that keeps the patch inside the bbox.
    x0 = random.randint(left, right - patch_size)
    y0 = random.randint(top, bottom - patch_size)
    return image.crop((x0, y0, x0 + patch_size, y0 + patch_size))


class TissueDataset(Dataset):
    """Tissue slides + labels with selectable mask-aware cropping.

    Args:
        img_dir: folder containing `img_*.png` (and `mask_*.png`) files.
        labels_file: CSV with `sample_index,label` columns. None at test time.
        transform: torchvision transform applied to the (cropped) image.
        is_test: when True, __getitem__ returns (image, filename) instead of
            (image, label). Filenames are sorted so predictions stay aligned.
        sampling: "bbox" (deterministic mask bbox crop) or "patches"
            (random within-bbox patch at native resolution).
        patch_size: patch side length in pixels for `sampling="patches"`.
    """

    def __init__(
        self,
        img_dir: str,
        labels_file: str | None = None,
        transform=None,
        is_test: bool = False,
        sampling: str = "bbox",
        patch_size: int = 224,
    ):
        if sampling not in ("bbox", "patches"):
            raise ValueError(f"sampling must be 'bbox' or 'patches', got {sampling!r}")
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test
        self.sampling = sampling
        self.patch_size = patch_size

        if is_test:
            self.labels_df = None
            self.image_files = sorted(
                f for f in os.listdir(img_dir)
                if f.startswith("img_") and f.endswith(".png")
            )
        else:
            if labels_file is None:
                raise ValueError("labels_file is required when is_test=False")
            labels_df = pd.read_csv(labels_file)
            # The released dataset has a few label rows with no matching image
            # file; drop them so we don't silently substitute black images.
            available = {
                f for f in os.listdir(img_dir)
                if f.startswith("img_") and f.endswith(".png")
            }
            mask = labels_df["sample_index"].isin(available)
            dropped = int((~mask).sum())
            if dropped:
                print(f"[dataset] dropped {dropped} label rows with no image file")
            self.labels_df = labels_df[mask].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.image_files) if self.is_test else len(self.labels_df)

    def _load(self, img_name: str) -> Image.Image:
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        mask_path = os.path.join(self.img_dir, img_name.replace("img_", "mask_"))
        if not os.path.exists(mask_path):
            return image

        mask = Image.open(mask_path)
        bbox = _bbox_from_mask(mask)
        if bbox is None:
            return image

        if self.sampling == "bbox":
            return image.crop(bbox)
        return _sample_patch_in_bbox(image, bbox, self.patch_size)

    def labels(self) -> list[int]:
        """Integer labels for the whole dataset (useful for class weighting)."""
        if self.is_test:
            raise RuntimeError("Test split has no labels.")
        return [LABEL_MAP[s] for s in self.labels_df["label"]]

    def __getitem__(self, idx: int):
        if self.is_test:
            img_name = self.image_files[idx]
            image = self._load(img_name)
            if self.transform is not None:
                image = self.transform(image)
            return image, img_name

        img_name = self.labels_df.iloc[idx, 0]
        label = LABEL_MAP[self.labels_df.iloc[idx, 1]]
        image = self._load(img_name)
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


class RepeatedDataset(Dataset):
    """Repeat each underlying sample `k` times.

    Use case: with `TissueDataset(sampling="patches")`, the random
    in-bbox crop happens inside __getitem__, so visiting the same index
    twice gives two different patches of the same slide. Wrapping the
    train Subset in `RepeatedDataset(k=K)` means we see K different
    patches per slide per epoch - a simple way to crank up the effective
    dataset size without changing training-loop or sampler code.
    """

    def __init__(self, base: Dataset, k: int):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.base = base
        self.k = k

    def __len__(self) -> int:
        return len(self.base) * self.k

    def __getitem__(self, idx: int):
        return self.base[idx % len(self.base)]


def build_transforms(image_size: int = 224, train: bool = True):
    """Standard ImageNet-style preprocessing, with augmentations at train time."""
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            # Histology slides have meaningful color variation between labs;
            # mild jitter helps generalization without erasing the signal.
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
