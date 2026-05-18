"""Tests for `src.utils` — label map, class weights, seeding."""

from __future__ import annotations

import random

import numpy as np
import torch

from src.utils import IDX_TO_LABEL, LABEL_MAP, class_weights, set_seed


def test_label_map_is_bijective():
    assert len(LABEL_MAP) == 4
    assert set(LABEL_MAP.values()) == {0, 1, 2, 3}
    for k, v in LABEL_MAP.items():
        assert IDX_TO_LABEL[v] == k


def test_class_weights_sum_to_num_classes():
    """Inverse-frequency weights should satisfy sum(counts * weights) == N
    (so the per-batch loss expectation stays in the same range as
    unweighted CE)."""
    labels = [0, 0, 0, 1, 1, 2, 3]
    w = class_weights(labels, num_classes=4)
    n = len(labels)
    weighted_sum = sum(labels.count(c) * w[c].item() for c in range(4))
    assert abs(weighted_sum - n) < 1e-6


def test_class_weights_handle_empty_class():
    """A class with zero samples shouldn't blow up the formula."""
    w = class_weights([0, 0, 1, 1, 2, 2], num_classes=4)
    assert torch.isfinite(w).all()


def test_set_seed_makes_random_deterministic():
    set_seed(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(123)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b
