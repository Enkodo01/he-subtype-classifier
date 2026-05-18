"""Evaluate a trained checkpoint on the validation split.

Produces three artifacts in `--output-dir`:

- `val_report.txt`  — sklearn classification report (per-class P/R/F1).
- `confusion_matrix.png` — labelled confusion matrix.
- `errors.csv`      — the held-out images that were misclassified, sorted by
                      the predicted-class probability (most confident
                      mistakes first — usually the most diagnostic for
                      figuring out where the model is wrong).

The split is regenerated from `--seed` and `--val-fraction` using the same
`stratified_split` as training, so the evaluation set is exactly the one
held out during training (as long as the seed matches).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset

from .dataset import TissueDataset, build_transforms
from .models import build_model
from .train import stratified_split
from .utils import IDX_TO_LABEL, pick_device

CLASS_NAMES = ["Luminal A", "Luminal B", "HER2(+)", "Triple negative"]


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
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


def _plot_confusion(cm: np.ndarray, out_path: Path) -> None:
    """Saves a row-normalized confusion matrix as a PNG.

    Row-normalized = "given the true class is X, where do predictions go?",
    which is what I actually want to read off the figure.
    """
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    cm_norm = cm_norm / row_sums

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{v}\n{cm_norm[i, j]:.2f}",
                    ha="center", va="center", fontsize=9, color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device != "auto" else pick_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_val = TissueDataset(
        args.data_dir, args.labels,
        transform=build_transforms(args.image_size, train=False),
        sampling="bbox",
    )
    train_idx, val_idx = stratified_split(base_val.labels(), args.val_fraction, args.seed)
    val_ds = Subset(base_val, val_idx)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    print(f"val set: {len(val_ds)} images "
          f"(seed={args.seed}, val_fraction={args.val_fraction})")

    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    preds, probs, targets = [], [], []
    file_names: list[str] = []
    # We need filenames for errors.csv but TissueDataset in label mode returns
    # tensors. Recover them by indexing the underlying dataframe in val order.
    df = base_val.labels_df
    for i in val_idx:
        file_names.append(df.iloc[i, 0])

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            out = model(images)
            p = F.softmax(out, dim=1)
            preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
            probs.extend(p.cpu().numpy().tolist())
            targets.extend(labels.numpy().tolist())

    probs_arr = np.asarray(probs)
    preds_arr = np.asarray(preds)
    targets_arr = np.asarray(targets)

    report = classification_report(
        targets_arr, preds_arr,
        labels=[0, 1, 2, 3], target_names=CLASS_NAMES, digits=4,
    )
    (output_dir / "val_report.txt").write_text(report)
    print(report)

    cm = confusion_matrix(targets_arr, preds_arr, labels=[0, 1, 2, 3])
    _plot_confusion(cm, output_dir / "confusion_matrix.png")

    wrong = preds_arr != targets_arr
    err_rows = []
    for i, is_wrong in enumerate(wrong):
        if not is_wrong:
            continue
        err_rows.append({
            "sample_index": file_names[i],
            "true": IDX_TO_LABEL[int(targets_arr[i])],
            "predicted": IDX_TO_LABEL[int(preds_arr[i])],
            "p_predicted": float(probs_arr[i, preds_arr[i]]),
            "p_true": float(probs_arr[i, targets_arr[i]]),
        })
    err_df = pd.DataFrame(err_rows).sort_values("p_predicted", ascending=False)
    err_df.to_csv(output_dir / "errors.csv", index=False)

    summary = {
        "n_val": int(len(targets_arr)),
        "accuracy": float((preds_arr == targets_arr).mean()),
        "macro_f1": float(np.mean([
            _f1_for_class(targets_arr, preds_arr, c) for c in range(4)
        ])),
        "n_errors": int(wrong.sum()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nartifacts written under: {output_dir}/")


def _f1_for_class(y_true: np.ndarray, y_pred: np.ndarray, c: int) -> float:
    tp = int(((y_pred == c) & (y_true == c)).sum())
    fp = int(((y_pred == c) & (y_true != c)).sum())
    fn = int(((y_pred != c) & (y_true == c)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    main()
