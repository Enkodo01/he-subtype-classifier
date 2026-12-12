from __future__ import annotations

from collections import Counter

from src.train import make_splits, stratified_split

LABELS = [0] * 40 + [1] * 50 + [2] * 35 + [3] * 15


def test_no_test_fraction_keeps_the_original_split():
    train, val, test = make_splits(LABELS, 0.2, 0.0, seed=42)
    assert (train, val) == stratified_split(LABELS, 0.2, 42)
    assert test == []


def test_splits_are_disjoint_and_cover_everything():
    train, val, test = make_splits(LABELS, 0.2, 0.2, seed=0)
    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    assert sorted(train + val + test) == list(range(len(LABELS)))
    assert len(test) == 28 and len(val) == 28


def test_test_split_is_stratified():
    _, _, test = make_splits(LABELS, 0.2, 0.2, seed=1)
    counts = Counter(LABELS[i] for i in test)
    assert counts == {0: 8, 1: 10, 2: 7, 3: 3}
