"""Sweep patch-TTA depth K and plot validation macro-F1 vs K.

Loads a checkpoint once, regenerates the same stratified val split used
during training, and runs evaluation with K random in-bbox patches
averaged in probability space alongside the deterministic bbox view.
K=0 means "no patch TTA": one forward pass on the bbox crop only -
i.e. the headline number we report in the README. Increasing K should
trade compute for variance reduction.

Outputs:
- A `patch_tta_sweep.csv` with columns (k, accuracy, macro_f1).
- A `patch_tta_sweep.png` showing macro-F1 vs K.

Usage:
    python scripts/sweep_patch_tta.py \\
        --arch efficientnet_b0 \\
        --checkpoint runs/efficientnet_b0/best.pth \\
        --output-dir results/efficientnet_b0
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset

# Make `src.*` importable when run as `python scripts/...`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import TissueDataset, build_transforms  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import stratified_split  # noqa: E402
from src.utils import pick_device, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="efficientnet_b0",
                   choices=["efficientnet_b0", "vit_b_16", "vit_b_16_custom"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="dataset/train_data")
    p.add_argument("--labels", default="dataset/train_labels.csv")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ks", type=int, nargs="+",
                   default=[0, 1, 2, 4, 8, 16],
                   help="Patch-TTA counts to evaluate.")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


@torch.no_grad()
def _probs(model, images: torch.Tensor) -> torch.Tensor:
    return F.softmax(model(images), dim=1)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device != "auto" else pick_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Bbox-view loader (always evaluated, K=0 is just this).
    base_bbox = TissueDataset(
        args.data_dir, args.labels,
        transform=build_transforms(args.image_size, train=False),
        sampling="bbox",
    )
    _, val_idx = stratified_split(base_bbox.labels(),
                                  args.val_fraction, args.seed)
    bbox_loader = DataLoader(Subset(base_bbox, val_idx),
                             batch_size=args.batch_size, shuffle=False)

    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # Bbox predictions (the K=0 baseline) - collect once.
    bbox_probs: list[torch.Tensor] = []
    targets: list[int] = []
    for images, labels in bbox_loader:
        bbox_probs.append(_probs(model, images.to(device)).cpu())
        targets.extend(labels.tolist())
    bbox_probs_t = torch.cat(bbox_probs, dim=0)
    targets_arr = np.asarray(targets)

    # Pre-compute up to max(K) patch-view passes; we'll slice into them.
    max_k = max(args.ks)
    patch_passes: list[torch.Tensor] = []
    for k in range(max_k):
        set_seed(args.seed + 1000 + k)  # reproducible but different per pass
        patch_ds = TissueDataset(
            args.data_dir, args.labels,
            transform=build_transforms(args.image_size, train=False),
            sampling="patches",
        )
        loader = DataLoader(Subset(patch_ds, val_idx),
                            batch_size=args.batch_size, shuffle=False)
        batches = []
        for images, _ in loader:
            batches.append(_probs(model, images.to(device)).cpu())
        patch_passes.append(torch.cat(batches, dim=0))
        print(f"patch pass {k+1}/{max_k} done")

    rows = []
    for k in args.ks:
        # Average bbox + k patch views in probability space.
        stack = [bbox_probs_t] + patch_passes[:k]
        avg = torch.stack(stack, dim=0).mean(dim=0)
        preds = avg.argmax(dim=1).numpy()
        acc = accuracy_score(targets_arr, preds)
        f1 = f1_score(targets_arr, preds, average="macro")
        rows.append({"k": k, "accuracy": float(acc), "macro_f1": float(f1)})
        print(f"K={k:>2d}  acc={acc:.4f}  macro_f1={f1:.4f}")

    csv_path = output_dir / "patch_tta_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "accuracy", "macro_f1"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    ks = [r["k"] for r in rows]
    f1s = [r["macro_f1"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, f1s, marker="o", label="macro-F1")
    ax.plot(ks, accs, marker="s", label="accuracy")
    ax.set_xlabel("number of patch views averaged with bbox view (K)")
    ax.set_ylabel("validation score")
    ax.set_title("Patch-TTA sweep")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plot_path = output_dir / "patch_tta_sweep.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
