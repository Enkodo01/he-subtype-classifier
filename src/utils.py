"""Small helpers used across training and evaluation."""

import os
import random

import numpy as np
import torch

LABEL_MAP: dict[str, int] = {
    "Luminal A": 0,
    "Luminal B": 1,
    "HER2(+)": 2,
    "Triple negative": 3,
}
IDX_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_MAP.items()}


def set_seed(seed: int = 42) -> None:
    """Make a run reproducible up to CUDA non-determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Note: cudnn.deterministic=True slows things down quite a bit; only
    # turn it on when chasing a reproducibility bug.


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(labels: list[int], num_classes: int = 4) -> torch.Tensor:
    """Inverse-frequency weights for CrossEntropyLoss.

    The training set is quite imbalanced (Triple negative is ~10% of the
    samples) so we weight the loss instead of resampling - keeps the data
    pipeline simple and worked well enough in practice.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0  # avoid div-by-zero on an empty class
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)
