# Breast cancer subtype classification from H&E patches

Four-class classification of breast cancer molecular subtypes — Luminal A,
Luminal B, HER2(+), Triple negative — from hematoxylin-and-eosin
histopathology patches. Originally an entry for a course-level
Kaggle-style challenge; cleaned up here as a self-contained study of
small-data discipline on a medical-imaging task.

This repo contains:

- Two backbones (EfficientNet-B0 [[1]](#references), ViT-B/16
  [[2]](#references)) trained from ImageNet weights, plus a from-scratch
  ViT-B/16 implementation (`src/vit.py`) whose forward pass matches
  torchvision within fp32 noise when initialized from the same weights.
- Two mask-aware cropping strategies: a deterministic mask-bounding-box
  crop and a random within-bbox patch sampler that acts as a
  foreground-aware augmentation.
- A reproducible training/evaluation pipeline with stratified split,
  class-weighted loss, cosine schedule [[3]](#references), early
  stopping, test-time augmentation (flip and patch ensembles),
  confusion-matrix plotting, and a worst-mistakes CSV.

All numbers below are reported on the held-out 20% stratified split
(seed 42, 117 images). Full per-class reports, confusion matrices,
training histories and worst-mistake CSVs for each run are under
[`results/`](results/).

## Data

The dataset comes from a private course challenge (*Grumpy Doctogres
Challenge*) and is not redistributable; it is not included in this
repository. To reproduce the runs, place the files under `dataset/` at
the repo root with this layout:

```
dataset/
├── train_labels.csv          # sample_index,label
├── train_data/
│   ├── img_0000.png          # H&E-stained tissue patch (RGB)
│   ├── mask_0000.png         # binary foreground mask (cellular region)
│   ├── img_0001.png
│   └── ...
└── test_data/
    ├── img_0000.png
    ├── mask_0000.png
    └── ...
```

Class distribution in the training set (moderately imbalanced — Triple
negative is roughly a third the size of the most common class):

| index | label            | train count |
|------:|------------------|------------:|
| 0     | Luminal A        | 205         |
| 1     | Luminal B        | 220         |
| 2     | HER2(+)          | 189         |
| 3     | Triple negative  | 77          |

Images are PNGs of variable size (typically around 1200×1000 px). Each
`img_*.png` ships with a same-shape `mask_*.png` highlighting the
cellular region; the masks are sparse (median ~1% foreground in the full
image, ~7% inside the mask's bbox). A few rows in `train_labels.csv`
reference files that are missing on disk; the loader drops those silently.

![Three crops of the same slide](docs/figures/samples.png)

*Each row: original slide with the mask overlaid → deterministic
mask-bbox crop (`sampling=bbox`) → random within-bbox patch at native
resolution (`sampling=patches`).*

## Models

| Arch                | Source                       | Params | Image size |
|---------------------|------------------------------|-------:|------------|
| `efficientnet_b0`   | `torchvision.models`         | 5.3 M  | 224 × 224  |
| `vit_b_16`          | `torchvision.models`         | 86.6 M | 224 × 224  |
| `vit_b_16_custom`   | `src/vit.py` (reimplemented) | 86.6 M | 224 × 224  |

All three start from ImageNet-1k pretrained weights and have their
classification head replaced with a fresh `Linear(in, 4)`.

`vit_b_16_custom` is a ViT-B/16 reimplementation in a single ~250-line
file: `PatchEmbed` → 12 × pre-LN `TransformerBlock`
(MultiHeadSelfAttention + MLP) → CLS-token head. It does not use
torch's prebuilt `nn.MultiheadAttention` or `nn.TransformerEncoderLayer`
modules — the multi-head scaled-dot-product attention, the fused QKV
projection, and the residual stream are all written out explicitly. The
shapes match torchvision exactly so the same ImageNet state dict loads
in via a small key-remapping helper. We don't claim this as a research
contribution — the architecture is fixed (Dosovitskiy et al., 2020) and
the value is the skill demo: being able to read the paper and
reimplement it, and having the model as code we control for downstream
work (attention probing, partial fine-tuning, head pruning). A unit
test in `tests/test_vit.py` asserts logit parity with torchvision's
`vit_b_16` to within ~1e-4 in fp32 once both load the same state dict.

## Results

### Headline (macro-F1 on the 117-image val split, seed 42)

| Model              | Sampling            | Patches/slide/epoch | Val macro-F1 | Val accuracy |
|--------------------|---------------------|--------------------:|-------------:|-------------:|
| EfficientNet-B0    | bbox                | —                   | **0.4203**   | **0.4359**   |
| EfficientNet-B0    | patches             | 1                   | 0.3120       | 0.3077       |
| EfficientNet-B0    | patches             | 2                   | 0.2951       | 0.2991       |
| ViT-B/16 (torchvision) | bbox            | —                   | 0.3242       | 0.3248       |
| ViT-B/16 (custom)  | bbox                | —                   | 0.3172       | 0.3162       |

![Training curves for all four runs](docs/figures/training_curves.png)

Three takeaways from this table:

1. **Custom ViT lands on top of the torchvision ViT** (0.3172 vs
   0.3242 macro-F1, well within run-to-run noise). The reimplementation
   is correct end-to-end, not just at the forward-pass-parity level —
   see `tests/test_vit.py` for the unit-level check.
2. **EfficientNet-B0 beats both ViTs by ~10 macro-F1 points.** This
   matches the prior going in: at ~460 training images the CNN's
   spatial inductive bias is hard to beat with a generic transformer
   that has 16× more parameters and no domain-specific pretraining.
   The two ViTs are the same architecture and produce identical fp32
   logits given identical weights, so the gap is about inductive bias
   and not implementation drift.
3. **Patch sampling underperformed bbox cropping** (0.312 vs 0.420
   macro-F1), and doubling the number of patches seen per slide per
   epoch (K=2) didn't recover it (0.295). We hypothesized that random
   native-resolution patches would act as a stronger foreground-aware
   augmentation. In practice the deterministic bbox view, which shows
   the network the entire tissue region, carries more signal than any
   single in-bbox patch — and feeding the model more such patches per
   epoch doesn't help either. The post-mortem is in
   [Notes on the choices](#notes-on-the-choices).

### Per-class breakdown — best EfficientNet-B0

| Class           | Precision | Recall |    F1 | Support |
|-----------------|----------:|-------:|------:|--------:|
| Luminal A       |     0.531 |  0.531 | 0.531 |      32 |
| Luminal B       |     0.500 |  0.366 | 0.423 |      41 |
| HER2(+)         |     0.389 |  0.467 | 0.424 |      30 |
| Triple negative |     0.263 |  0.357 | 0.303 |      14 |

The pattern tracks the class distribution — performance follows
support, with Triple negative (14 val images, ~11% of the training set)
the weakest by a wide margin. The confusion matrix below shows most of
its predictions splash into the Luminal classes rather than into
HER2(+), which lines up with the morphological overlap between Triple
negative and the hormone-receptor-positive subtypes at this
resolution.

![EfficientNet confusion matrix](results/efficientnet_b0/confusion_matrix.png)

### Patch-TTA depth sweep (inference side)

To check whether averaging more in-bbox patches at inference time helps,
we ran `scripts/sweep_patch_tta.py` with `K ∈ {0, 1, 2, 4, 8, 16}`
random patch views averaged in probability space alongside the
deterministic bbox view (K=0 = pure bbox view = the headline number
above). We ran the sweep on two checkpoints: the bbox-trained
EfficientNet and the patches-trained EfficientNet.

| K  | bbox-trained F1 | patches-trained F1 |
|---:|----------------:|-------------------:|
| 0  | **0.4203**      | 0.3120             |
| 1  | 0.3375          | 0.2775             |
| 2  | 0.3077          | **0.3412**         |
| 4  | 0.3016          | 0.2911             |
| 8  | 0.2391          | 0.2353             |
| 16 | 0.2567          | 0.2839             |

| Bbox-trained checkpoint | Patches-trained checkpoint |
|---|---|
| ![](results/efficientnet_b0/patch_tta_sweep.png) | ![](results/efficientnet_b0_patches/patch_tta_sweep.png) |

Two observations:

- For the **bbox-trained** model, *any* patch-TTA hurts. The model
  learned what to look at at the bbox-downsampled scale, and averaging
  in predictions from native-resolution local patches just drags it
  toward an out-of-distribution view. K=1 already costs 8 macro-F1
  points, K=16 costs 16.
- For the **patches-trained** model the curve is non-monotonic but the
  best point is K=2 (0.3412), modestly above its K=0 baseline (0.3120).
  Beyond K=2 the score drifts down again — additional patch ensembles
  add variance without new signal.

The CSV and per-K predictions are at
[`results/efficientnet_b0/patch_tta_sweep.csv`](results/efficientnet_b0/patch_tta_sweep.csv)
and the corresponding file under
[`results/efficientnet_b0_patches/`](results/efficientnet_b0_patches/).

## Reproducing the results

```bash
# 1. install deps (CPU/MPS works; CUDA recommended for ViT)
pip install -r requirements.txt

# 2. place the dataset under dataset/ as described in the Data section

# 3. train (writes best checkpoint + history.json to runs/<arch>/)
python -m src.train --arch efficientnet_b0                                          --epochs 20
python -m src.train --arch efficientnet_b0 --sampling patches                       --epochs 20
python -m src.train --arch efficientnet_b0 --sampling patches --patches-per-epoch 2 --epochs 12
python -m src.train --arch vit_b_16                                                 --epochs 15 --lr 1e-4
python -m src.train --arch vit_b_16_custom                                          --epochs 15 --lr 5e-5

# 4. evaluate (writes confusion_matrix.png, val_report.txt, errors.csv)
python -m src.evaluate --arch efficientnet_b0 \
    --checkpoint runs/efficientnet_b0/best.pth \
    --output-dir runs/efficientnet_b0

# 5. patch-TTA depth sweep
python scripts/sweep_patch_tta.py --arch efficientnet_b0 \
    --checkpoint runs/efficientnet_b0/best.pth \
    --output-dir results/efficientnet_b0

# 6. predict on the unlabeled test set
python -m src.predict --arch efficientnet_b0 \
    --checkpoint runs/efficientnet_b0/best.pth \
    --patch-tta 4 \
    --output submission_efficientnet.csv

# 7. plot training curves for one or more runs
python scripts/plot_history.py \
    runs/efficientnet_b0/history.json \
    runs/efficientnet_b0_patches/history.json \
    --labels bbox patches \
    --out docs/figures/training_curves.png
```

Training defaults: AdamW (`lr=1e-4`, `weight_decay=1e-4`) [[3]](#references),
cosine schedule, gradient clipping (`max_norm=1.0`), early stopping with
patience 5 on validation macro-F1.

We ran everything on Apple Silicon CPU because MPS (PyTorch 2.8 on this
machine) was producing NaN losses with class-weighted CE and gradient
clipping alone wasn't enough to stabilize it. CUDA is fine — pass
`--device cuda`.

## Notes on the choices

A few things that aren't obvious from the code:

- **Why class-weighted loss instead of `WeightedRandomSampler`?**
  At ~460 training images, oversampling the rare class shows the model
  the *same* small Triple-negative images over and over, which is a
  fast track to overfitting. Class weighting moves the bias into the
  loss term: one fewer moving part and the model still sees each image
  exactly once per epoch.
- **Why crop to the mask bbox?** Slides are mostly blank space (median
  ~1% mask coverage). The bbox+pad crop removes that, and resizing to
  224 puts the cellular region near the model's effective receptive
  field. The mask itself is sparse inside the bbox too (~7%), so we
  don't apply it as a hard pixel mask — it just tells us where to look.
- **Why patch sampling, and why it underperformed.** The bbox crop is
  a single deterministic view per slide. Random in-bbox patches give
  the model a different native-resolution window of the tissue every
  epoch, which we expected to act like a stronger foreground-aware
  augmentation. It did not improve val macro-F1 in these runs, and the
  most likely reason is that subtype classification depends on the
  *architectural* layout of cells across the whole tissue region
  (trabecular and glandular patterns are subtype-discriminative in the
  histology literature) — a 224×224 native-resolution patch keeps
  cellular detail but throws away most of that layout, while the bbox
  view downsamples but preserves it. The patch-TTA sweep in the
  Results section is consistent: even with K=16 ensembled patches we
  don't recover the bbox-trained baseline. Eval always uses bbox so
  the regimes are directly comparable.
- **Why a custom ViT?** Two reasons. (1) Skill demo: implementing the
  architecture from scratch, hitting fp32 logit parity with torchvision,
  and writing a test that proves it. (2) Headroom: with the architecture
  in our own file, things like attention-rollout visualization, head-level
  dropout schedules, or partial fine-tuning experiments are local edits
  rather than monkey-patches on a library module. We don't claim
  architectural novelty — it is the ViT from Dosovitskiy et al.
- **Why ViT-B/16 alongside the CNN?** Putting both backbones in the
  same training script makes the comparison fair (same split, same
  loss, same augmentations). The result is what we expected: CNN
  locality bias wins at this dataset size. With more data and/or a
  domain-pretrained ViT (one of the histopath SSL backbones) the gap
  would likely close or invert.
- **Why no k-fold?** A single stratified 80/20 split is faster to
  iterate on, and on a dataset this small k-fold mostly trades
  training time for a tighter error bar on a number that already moves
  with seed. For a paper we would; for this repo a fixed split is
  more honest about what one training run delivers.

## What we'd try next

- A histopath-pretrained ViT (PathDino, UNI, HIPT). Generic ImageNet
  pretraining leaves a lot on the table here.
- Multi-instance learning: aggregate per-slide predictions from many
  patches with attention pooling, instead of a single bbox view.
- A short seed-sweep of the train/val split — the seed noise on
  macro-F1 is large enough at N=117 that the headline number really
  ought to come with an error bar.

## References

1. M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for
   Convolutional Neural Networks.* ICML 2019.
   [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
2. A. Dosovitskiy et al. *An Image is Worth 16×16 Words: Transformers
   for Image Recognition at Scale.* ICLR 2021.
   [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
3. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization*
   (AdamW). ICLR 2019.
   [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)

## Repository layout

```
.
├── docs/figures/          # figures used in this README
├── results/               # per-run reports + plots (committed)
├── runs/                  # local training artifacts (gitignored)
├── scripts/
│   ├── plot_history.py        # training-curve plots
│   ├── sweep_patch_tta.py     # inference-side K sweep
│   └── visualize_samples.py   # bbox/patch dataset visualization
├── src/
│   ├── dataset.py         # TissueDataset + bbox/patch sampling + RepeatedDataset
│   ├── evaluate.py        # confusion matrix + per-class report + errors CSV
│   ├── models.py          # build_model factory
│   ├── predict.py         # inference + flip/patch TTA + submission CSV
│   ├── train.py           # training loop, CLI
│   ├── utils.py           # seeding, device, class weights
│   └── vit.py             # custom ViT-B/16 (matches torchvision in fp32)
├── tests/                 # pytest tests (run in CI)
├── .github/workflows/     # CI: ruff + pytest on push/PR
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT — see [`LICENSE`](LICENSE).
