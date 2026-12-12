"""Training entry point.

Stratified 80/20 split, class-weighted cross-entropy, cosine LR schedule,
early stopping on validation macro-F1. Saves the best checkpoint and a JSON
log of per-epoch metrics.

Early stopping picks the best epoch on the validation split, so the validation
score of the best checkpoint is optimistic. With --test-fraction, a stratified
test split is held out first and the best checkpoint is scored on it once.

The `--sampling` flag selects how the training images are cropped from the
mask region:

- `bbox`   - deterministic crop to the mask bbox, then resize to 224 (baseline).
- `patches` - random 224×224 crop inside the mask bbox at native resolution
              (foreground-aware augmentation).

The validation view always uses `bbox` so the held-out score is comparable
across sampling strategies.

Usage:
    python -m src.train --arch efficientnet_b0 --epochs 20
    python -m src.train --arch efficientnet_b0 --sampling patches --epochs 20
    python -m src.train --arch vit_b_16        --epochs 20 --lr 1e-4
    python -m src.train --arch vit_b_16_custom --epochs 20 --lr 1e-4
"""

import argparse
import json
import ssl
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from .dataset import RepeatedDataset, TissueDataset, build_transforms
from .models import build_model
from .utils import class_weights, pick_device, set_seed

# Some MPS/Mac setups choke on torchvision's weight download; this is a known
# Python-on-macOS cert issue. Toggle it off when pulling pretrained weights.
ssl._create_default_https_context = ssl._create_unverified_context


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="efficientnet_b0",
                   choices=["efficientnet_b0", "vit_b_16", "vit_b_16_custom"])
    p.add_argument("--data-dir", default="dataset/train_data")
    p.add_argument("--labels", default="dataset/train_labels.csv")
    p.add_argument("--output-dir", default="runs/exp")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--sampling", default="bbox", choices=["bbox", "patches"],
                   help="bbox (deterministic mask crop) or patches "
                        "(random within-mask crop, train view only).")
    p.add_argument("--patches-per-epoch", type=int, default=1,
                   help="With --sampling patches: see each slide K times "
                        "per epoch with a different random patch. K=1 is "
                        "the default (one patch/slide/epoch).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0,
                   help="max gradient norm; 0 disables. Helps avoid NaN on MPS.")
    p.add_argument("--patience", type=int, default=5,
                   help="early-stop after N epochs without F1 improvement")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--test-fraction", type=float, default=0.0,
                   help="fraction held out as a test split, used neither for "
                        "training nor for early stopping (0 = no test split)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--no-class-weights", action="store_true",
                   help="Disable inverse-frequency class weighting in the loss.")
    return p.parse_args()


def stratified_split(all_labels: list[int], val_fraction: float, seed: int):
    indices = np.arange(len(all_labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        stratify=all_labels,
        random_state=seed,
    )
    return train_idx.tolist(), val_idx.tolist()


def make_splits(all_labels: list[int], val_fraction: float, test_fraction: float, seed: int):
    """Stratified train/val/test indices. The test split is drawn first; with
    test_fraction=0 the train/val split is the plain stratified 80/20 one."""
    rest = list(range(len(all_labels)))
    test_idx: list[int] = []
    if test_fraction > 0:
        rest, test_idx = train_test_split(rest, test_size=test_fraction,
                                          stratify=all_labels, random_state=seed)
    rel_train, rel_val = stratified_split([all_labels[i] for i in rest],
                                          val_fraction / (1 - test_fraction), seed)
    return [rest[i] for i in rel_train], [rest[i] for i in rel_val], list(test_idx)


def run_epoch(model, loader, criterion, optimizer, device, train: bool, grad_clip: float = 0.0):
    model.train() if train else model.eval()
    total_loss, total_n = 0.0, 0
    preds, targets = [], []

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_n += images.size(0)
            preds.extend(outputs.argmax(dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / max(total_n, 1),
        "f1_macro": f1_score(targets, preds, average="macro"),
        "preds": preds,
        "targets": targets,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device != "auto" else pick_device()
    print(f"device: {device} | arch: {args.arch}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Build two dataset views over the same files: one with aug, one without.
    # Validation always uses the deterministic bbox crop, regardless of how
    # we sampled at train time, so val scores are comparable across runs.
    base_train = TissueDataset(args.data_dir, args.labels,
                               transform=build_transforms(args.image_size, train=True),
                               sampling=args.sampling,
                               patch_size=args.image_size)
    base_val = TissueDataset(args.data_dir, args.labels,
                             transform=build_transforms(args.image_size, train=False),
                             sampling="bbox")

    all_labels = base_train.labels()
    train_idx, val_idx, test_idx = make_splits(all_labels, args.val_fraction,
                                               args.test_fraction, args.seed)
    train_ds = Subset(base_train, train_idx)
    if args.patches_per_epoch > 1:
        if args.sampling != "patches":
            raise SystemExit("--patches-per-epoch > 1 only makes sense with "
                             "--sampling patches")
        train_ds = RepeatedDataset(train_ds, k=args.patches_per_epoch)
    val_ds = Subset(base_val, val_idx)
    print(f"train: {len(train_ds)} (K={args.patches_per_epoch} patches/slide) "
          f"| val: {len(val_ds)} | test: {len(test_idx)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False)

    if args.no_class_weights:
        weights = None
        print("class weighting: disabled")
    else:
        weights = class_weights([all_labels[i] for i in train_idx]).to(device)
        print(f"class weights: {weights.tolist()}")

    model = build_model(args.arch).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device,
                       train=True, grad_clip=args.grad_clip)
        scheduler.step()
        va = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"epoch {epoch:02d} | "
              f"train loss {tr['loss']:.4f} f1 {tr['f1_macro']:.4f} | "
              f"val loss {va['loss']:.4f} f1 {va['f1_macro']:.4f}")
        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"], "train_f1": tr["f1_macro"],
            "val_loss": va["loss"], "val_f1": va["f1_macro"],
        })

        if va["f1_macro"] > best_f1:
            best_f1 = va["f1_macro"]
            no_improve = 0
            torch.save(model.state_dict(), output_dir / "best.pth")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"early stop at epoch {epoch} (best val f1 {best_f1:.4f})")
                break

        with open(output_dir / "history.json", "w") as f:
            json.dump({"best_f1": best_f1, "history": history}, f, indent=2)

    # Final per-class report on the validation set using the best weights.
    model.load_state_dict(torch.load(output_dir / "best.pth", map_location=device))
    va = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
    target_names = ["Luminal A", "Luminal B", "HER2(+)", "Triple negative"]
    report = classification_report(va["targets"], va["preds"],
                                   labels=[0, 1, 2, 3],
                                   target_names=target_names, digits=4)
    print("\nBest model - validation report:\n" + report)
    with open(output_dir / "val_report.txt", "w") as f:
        f.write(report)

    print(f"\nbest val macro-F1: {best_f1:.4f}")

    if test_idx:
        test_loader = DataLoader(Subset(base_val, test_idx), batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.num_workers)
        te = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
        best_epoch = max(history, key=lambda h: h["val_f1"])["epoch"]
        summary = {
            "seed": args.seed,
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "best_epoch": best_epoch, "epochs_run": len(history),
            "val_macro_f1": best_f1,
            "test_macro_f1": te["f1_macro"],
            "test_accuracy": float(np.mean(np.array(te["preds"]) == np.array(te["targets"]))),
        }
        with open(output_dir / "test_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"test macro-F1: {te['f1_macro']:.4f} (n={len(test_idx)})")
    print(f"artifacts: {output_dir}/")


if __name__ == "__main__":
    main()
