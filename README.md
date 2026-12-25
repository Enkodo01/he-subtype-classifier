# Breast cancer subtype classification from H&E images

[![ci](https://github.com/Enkodo01/he-subtype-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Enkodo01/he-subtype-classifier/actions/workflows/ci.yml)

Predicting the molecular subtype of a breast cancer (Luminal A, Luminal B, HER2+ or triple negative) from a hematoxylin and eosin (H&E) image of the tissue, on the 581 labelled images of a course challenge. The repository compares EfficientNet-B0 and ViT-B/16 fine-tuned from ImageNet, two ways of cropping the tissue, and a ViT-B/16 written by hand in [`src/vit.py`](src/vit.py) that gives the same logits as torchvision's when both load the same weights.

- The task is hard with this little data. On 5 random splits with a test set held out from training and early stopping, EfficientNet-B0 reaches a macro-F1 of 0.32 ± 0.07, against 0.24 for random guessing, and between 0.25 and 0.42 depending on the split. Its accuracy (0.34) is no better than always predicting the largest class (0.35).
- On a single validation split with one seed, EfficientNet-B0 (0.42 macro-F1) is ahead of both ViT-B/16 (0.32), which had shorter schedules. This split was also used for early stopping, and 0.42 is at the top of the range above, so these scores are optimistic.
- On the same split, training on the bounding box of the mask scores higher than training on random patches at full resolution (0.42 against 0.31). Validation uses bounding-box crops, which favours the first, but averaging patches at test time does not close the gap either (0.34).

## Data

The data comes from a course challenge (*Grumpy Doctogres Challenge*) and cannot be redistributed. To run the code, put it under `dataset/`:

```
dataset/
├── train_labels.csv          # sample_index,label
├── train_data/
│   ├── img_0000.png          # H&E image (RGB)
│   ├── mask_0000.png         # binary mask of the regions of interest
│   └── ...
└── test_data/                # unlabelled images and masks, for the challenge submission
```

`train_labels.csv` has 691 rows. 110 images of the release were corrupted on purpose. I deleted them before training, and the loader drops their label rows. The 581 remaining images are moderately imbalanced:

| Class | Images |
|---|---:|
| Luminal A | 158 |
| Luminal B | 204 |
| HER2+ | 150 |
| Triple negative | 69 |

Most images are 1024 px wide and about 1100 px high, and the largest reach 3914 × 4233 px. Each comes with a mask of regions of interest, which usually covers only part of the tissue: a median of 1% of the image, and about 6% of the bounding box of the mask. No two images are duplicates (checked with a perceptual hash over all pairs). The labels have no patient or slide identifier, so images of one patient may be on both sides of a split, which would make the scores optimistic.

![Three views of the same image](docs/figures/samples.png)

*Each row: the image with its mask, the crop to the bounding box of the mask (`--sampling bbox`), and a random patch inside that box at full resolution (`--sampling patches`). The crop is resized to 224 × 224 without keeping its aspect ratio, and when the box is smaller than 224 px the patch falls back to the crop (last row).*

## Models

| Model | Source | Parameters | Input |
|---|---|---:|---|
| `efficientnet_b0` | torchvision | 4.0M | 224 × 224 |
| `vit_b_16` | torchvision | 85.8M | 224 × 224 |
| `vit_b_16_custom` | [`src/vit.py`](src/vit.py) | 85.8M | 224 × 224 |

All three start from ImageNet-1k weights, with a new 4-class linear head (parameter counts include it). The custom ViT-B/16 is a single file of under 300 lines: patch embedding, 12 pre-norm transformer blocks with multi-head attention written out by hand (no `nn.MultiheadAttention`), and a class-token head. Its parameters have the same shapes as torchvision's, so the ImageNet weights load through a key mapping, and [`tests/test_vit.py`](tests/test_vit.py) checks that both models give the same logits within 1e-4 in float32, with random noise added to every parameter. Having the model as plain code makes attention maps or partial fine-tuning simple edits.

Training: AdamW (lr 1e-4, weight decay 1e-4), cosine schedule, gradient clipping at 1.0, cross-entropy weighted by the inverse class frequency, and early stopping on the validation macro-F1 (patience 5 by default; the settings of each run are in `results/*/config.json`). The `efficientnet_b0` and `vit_b_16` runs predate the `--sampling` option and used bounding-box crops.

## Results

### Held-out estimate over 5 splits

Each split keeps 20% of the images as a test set (117 images), stratified by class, and splits the rest into training (60%) and validation (20%, for early stopping). EfficientNet-B0 with bounding-box crops, test scores of the checkpoint chosen on validation:

| Split seed | Best epoch | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---:|---:|---:|---:|---:|
| 0 | 5 | 0.294 | 0.254 | 0.308 |
| 1 | 5 | 0.300 | 0.420 | 0.436 |
| 2 | 2 | 0.301 | 0.291 | 0.308 |
| 3 | 16 | 0.341 | 0.342 | 0.368 |
| 4 | 4 | 0.364 | 0.272 | 0.299 |
| **mean ± std** | | 0.320 ± 0.031 | **0.316 ± 0.067** | 0.344 ± 0.058 |

- The test macro-F1 varies from 0.25 to 0.42 between splits of the same data: with 117 test images, one split says little, and the 0.42 of the comparison below is within this range.
- The validation score of the chosen checkpoint (0.32 on average) is no better a guide: it is higher than the test score in 3 splits of 5 and lower in 2.
- On the same test sets, always predicting Luminal B gives an accuracy of 0.350 and a macro-F1 of 0.130, and uniform random guessing about 0.25 and 0.24. The gain in macro-F1 over random guessing is small for 5 splits (one-sample t-test against 0.24: p = 0.06). The accuracy is no better than the majority class, probably because the weighted loss trades accuracy for macro-F1.
- The seed sets both the split and the initialisation, and the 5 test sets overlap, so the ± is a spread over splits, not a standard error.

### Comparison on one validation split

The comparisons below were all run on one stratified 80/20 split (seed 42, 117 validation images). The same split chose the best epoch, so the scores are optimistic and differences of a few points are within the noise of a single split.

| Model | Cropping | Patches per image per epoch | Validation macro-F1 | Validation accuracy |
|---|---|---:|---:|---:|
| EfficientNet-B0 | bounding box | | **0.420** | **0.436** |
| EfficientNet-B0 | random patches | 1 | 0.312 | 0.308 |
| EfficientNet-B0 | random patches | 2 | 0.295 | 0.299 |
| ViT-B/16 (torchvision) | bounding box | | 0.324 | 0.325 |
| ViT-B/16 (custom) | bounding box | | 0.317 | 0.316 |

![Training curves of the five runs](docs/figures/training_curves.png)

- **EfficientNet-B0 is ahead of both ViTs by about 10 points, but the comparison is not fair.** The ViTs had shorter cosine schedules (8 and 12 epochs against 20), and the custom one a lower learning rate. EfficientNet-B0 and the custom ViT were stopped by hand after 6 and 8 epochs, while torchvision's ran its full 8. It improved slowly until its 7th epoch, so it may be undertrained. A CNN's locality bias may help with about 460 training images, but these runs do not show it.
- **The two ViTs score the same**, but they were not trained with the same settings (learning rate 1e-4 and an 8-epoch schedule for torchvision's, 5e-5 and 12 epochs for the custom one), so this does not test the implementation. The logit test does.
- **The models trained on random patches score lower** (0.31 against 0.42), and seeing two patches per image per epoch does not help (0.30). Validation always uses the bounding-box crop, an input these models were not trained on, which may explain part of the gap. A 224 px patch also loses the arrangement of the tissue over the region (glandular or trabecular patterns, which vary between subtypes). These runs do not separate the two effects.
- The validation curves peak early: the best epoch of EfficientNet-B0 is the 3rd, after which validation F1 falls back to about 0.30 while the training loss keeps going down.

Per class, for the best EfficientNet-B0 ([`results/efficientnet_b0/`](results/efficientnet_b0/)):

| Class | Precision | Recall | F1 | Validation images |
|---|---:|---:|---:|---:|
| Luminal A | 0.531 | 0.531 | 0.531 | 32 |
| Luminal B | 0.500 | 0.366 | 0.423 | 41 |
| HER2+ | 0.389 | 0.467 | 0.424 | 30 |
| Triple negative | 0.263 | 0.357 | 0.303 | 14 |

Triple negative, the smallest class, is the hardest; its 9 errors are spread evenly over the three other classes.

![Confusion matrix of EfficientNet-B0](results/efficientnet_b0/confusion_matrix.png)

### Averaging patches at test time

[`scripts/sweep_patch_tta.py`](scripts/sweep_patch_tta.py) averages the probabilities of the bounding-box view and of K random patches (K = 0 is the bounding-box view alone), on the same validation split:

| K | Trained on bounding boxes | Trained on patches |
|---:|---:|---:|
| 0 | **0.420** | 0.312 |
| 1 | 0.338 | 0.278 |
| 2 | 0.308 | **0.341** |
| 4 | 0.302 | 0.291 |
| 8 | 0.239 | 0.235 |
| 16 | 0.257 | 0.284 |

For the model trained on bounding boxes, any patch makes things worse: patches at full resolution are a different input from the downsampled crops it learned on. For the model trained on patches, two patches help a little and more patches do not. With 117 images these differences are noisy.

| Trained on bounding boxes | Trained on patches |
|---|---|
| ![](results/efficientnet_b0/patch_tta_sweep.png) | ![](results/efficientnet_b0_patches/patch_tta_sweep.png) |

## Design choices

- **Class-weighted loss rather than oversampling.** With about 460 training images, oversampling shows the same few triple-negative images many times per epoch, which favours overfitting. Weighting the loss keeps one pass over each image per epoch.
- **Crop to the mask, not mask the pixels.** The regions of interest cover a median of 1% of each image. The crop keeps their bounding box before the resize to 224 px, which removes the background and also the tissue outside the box. The mask is sparse even inside its box, so it is only used to locate the regions.
- **Training on CPU.** On Apple Silicon (PyTorch 2.8), MPS gave NaN losses with the class-weighted loss even with gradient clipping. CUDA works with `--device cuda`.

## Next steps

- A ViT pretrained on histopathology (UNI, PathDino, HIPT) instead of ImageNet.
- Multiple-instance learning: attention pooling over many patches of an image instead of a single view.
- Repeated splits and several seeds for every model, not only the reference EfficientNet-B0.
- An evaluation of the patch models on averaged patches alone, without the bounding-box view.

## Reproducing the results

```bash
pip install -r requirements.txt
# On macOS, if the download of the ImageNet weights fails with a certificate error,
# run the Install Certificates.command script that comes with python.org builds.

# Held-out estimate: EfficientNet-B0 on 5 splits with a test set
for s in 0 1 2 3 4; do
  python -m src.train --device cpu --arch efficientnet_b0 --seed $s --test-fraction 0.2 --output-dir runs/split_seed$s
done
python scripts/summarize_splits.py runs/split_seed* --out results/splits

# Comparison on the seed 42 validation split, with the settings of results/*/config.json
# (the epoch count also sets the length of the cosine schedule; early stopping ends runs sooner.
#  The EfficientNet-B0 and custom ViT runs were stopped by hand 3 epochs after their best epoch.)
python -m src.train --device cpu --arch efficientnet_b0 --epochs 20 --patience 5 --output-dir runs/efficientnet_b0
python -m src.train --device cpu --arch efficientnet_b0 --sampling patches --epochs 12 --patience 3 \
    --output-dir runs/efficientnet_b0_patches
python -m src.train --device cpu --arch efficientnet_b0 --sampling patches --patches-per-epoch 2 \
    --epochs 8 --patience 4 --output-dir runs/efficientnet_b0_patches_k2
python -m src.train --device cpu --arch vit_b_16 --epochs 8 --patience 3 --output-dir runs/vit_b_16
python -m src.train --device cpu --arch vit_b_16_custom --epochs 12 --lr 5e-5 --patience 8 \
    --output-dir runs/vit_b_16_custom

# Confusion matrix, per-class report and worst errors
python -m src.evaluate --arch efficientnet_b0 --checkpoint runs/efficientnet_b0/best.pth \
    --output-dir runs/efficientnet_b0

# Patches averaged at test time
python scripts/sweep_patch_tta.py --arch efficientnet_b0 --checkpoint runs/efficientnet_b0/best.pth \
    --output-dir results/efficientnet_b0

# Predictions on the unlabelled challenge test set
python -m src.predict --arch efficientnet_b0 --checkpoint runs/efficientnet_b0/best.pth \
    --output submission_efficientnet.csv

# Training curves
python scripts/plot_history.py runs/{efficientnet_b0,efficientnet_b0_patches,efficientnet_b0_patches_k2,vit_b_16,vit_b_16_custom}/history.json \
    --out docs/figures/training_curves.png

pytest -q
```

## Layout

```
src/
  dataset.py     dataset, bounding-box and patch sampling
  models.py      model factory
  vit.py         ViT-B/16 written from scratch
  train.py       training loop and command line
  evaluate.py    confusion matrix, per-class report, worst errors
  predict.py     predictions with flip and patch averaging
  utils.py       seeding, device, class weights
scripts/         training curves, patch averaging sweep, split summary, sample figure
results/         reports, figures and histories of every run
tests/           unit tests, run by GitHub Actions
```

## References

1. M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
2. A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
3. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)

## License

MIT, see [LICENSE](LICENSE).
