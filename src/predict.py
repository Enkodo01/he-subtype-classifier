"""Inference + submission CSV.

Loads a checkpoint, runs the test set, optionally with test-time augmentation,
and writes a `sample_index,label` CSV.

Two TTA modes are exposed; pick at most one (or neither):

- default (flip-TTA): original + horizontal flip + vertical flip, averaged
  in probability space.
- `--patch-tta K`: also average `K` random patch crops within the mask
  bbox at native resolution. Pairs naturally with `--sampling patches`
  training: same view distribution at train and test time.
- `--no-tta`: a single deterministic forward pass on the bbox crop.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import TissueDataset, build_transforms
from .models import build_model
from .utils import IDX_TO_LABEL, pick_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="efficientnet_b0",
                   choices=["efficientnet_b0", "vit_b_16", "vit_b_16_custom"])
    p.add_argument("--checkpoint", required=True, help="path to a .pth file")
    p.add_argument("--data-dir", default="dataset/test_data")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-tta", action="store_true",
                   help="Disable both flip-TTA and patch-TTA.")
    p.add_argument("--patch-tta", type=int, default=0,
                   help="Average over K additional random in-mask patches.")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


@torch.no_grad()
def _flip_tta(model, images: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(model(images), dim=1)
    probs = probs + F.softmax(model(torch.flip(images, dims=[3])), dim=1)
    probs = probs + F.softmax(model(torch.flip(images, dims=[2])), dim=1)
    return probs / 3.0


@torch.no_grad()
def _single(model, images: torch.Tensor) -> torch.Tensor:
    return F.softmax(model(images), dim=1)


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device != "auto" else pick_device()
    print(f"device: {device} | arch: {args.arch} | "
          f"flip-tta: {not args.no_tta} | patch-tta: {args.patch_tta}")

    bbox_view = TissueDataset(
        args.data_dir,
        transform=build_transforms(args.image_size, train=False),
        is_test=True,
        sampling="bbox",
    )
    loader = DataLoader(bbox_view, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    # Patch-TTA needs separate dataset views because the random crop happens
    # inside __getitem__ — we can't just flip the tensor here.
    patch_loaders: list[DataLoader] = []
    for _ in range(max(0, args.patch_tta)):
        ds = TissueDataset(
            args.data_dir,
            transform=build_transforms(args.image_size, train=False),
            is_test=True,
            sampling="patches",
        )
        patch_loaders.append(
            DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers)
        )

    model = build_model(args.arch).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Iterate all loaders in lockstep — shuffle=False everywhere so batches
    # line up by index.
    patch_iters = [iter(pl) for pl in patch_loaders]
    rows = []
    for images, names in loader:
        images = images.to(device)
        probs = _single(model, images) if args.no_tta else _flip_tta(model, images)

        for it in patch_iters:
            p_images, _ = next(it)
            probs = probs + _single(model, p_images.to(device))

        probs = probs / (1 + len(patch_iters))
        preds = probs.argmax(dim=1).cpu().numpy()
        for name, pred in zip(names, preds):
            rows.append({"sample_index": name, "label": IDX_TO_LABEL[int(pred)]})

    df = pd.DataFrame(rows).sort_values("sample_index").reset_index(drop=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
