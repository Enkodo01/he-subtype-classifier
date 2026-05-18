"""Plot training curves from a `history.json` produced by `src.train`.

Usage:
    python scripts/plot_history.py runs/efficientnet_b0/history.json
    python scripts/plot_history.py runs/eff_bbox/history.json runs/eff_patches/history.json \
        --labels bbox patches --out docs/figures/training_curves.png
"""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("histories", nargs="+", help="paths to history.json files")
    p.add_argument("--labels", nargs="*", default=None,
                   help="legend labels, one per history file")
    p.add_argument("--out", default=None,
                   help="output PNG path (default: alongside the first history)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    labels = args.labels or [Path(p).parent.name for p in args.histories]
    if len(labels) != len(args.histories):
        raise SystemExit("--labels must match the number of histories")

    out = Path(args.out) if args.out else Path(args.histories[0]).parent / "training_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for path, label in zip(args.histories, labels):
        with open(path) as f:
            data = json.load(f)
        history = data["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_loss"] for h in history], label=f"{label} (train)")
        axes[0].plot(epochs, [h["val_loss"]   for h in history], label=f"{label} (val)",
                     linestyle="--")
        axes[1].plot(epochs, [h["train_f1"]   for h in history], label=f"{label} (train)")
        axes[1].plot(epochs, [h["val_f1"]     for h in history], label=f"{label} (val)",
                     linestyle="--")

    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("macro-F1")
    axes[1].set_title("Macro-F1")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
