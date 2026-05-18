"""Model zoo.

Three backbones are exposed:

- `efficientnet_b0` — light convolutional baseline. Inductive bias for vision
  makes it competitive on small datasets like ours.
- `vit_b_16` — Vision Transformer from `torchvision.models`. Less inductive
  bias, more parameters, but ImageNet-pretrained weights transfer surprisingly
  well even at this scale.
- `vit_b_16_custom` — the same ViT-B/16 architecture re-implemented from
  scratch in `src/vit.py`, with a state-dict loader that pulls in
  torchvision's ImageNet weights. Same shape and same numerical behavior
  (logit parity within ~1e-5 in fp32); useful both as a sanity check on
  the implementation and as a starting point for experiments that need
  to touch the internals (attention probing, head pruning, etc.).

All three start from ImageNet-1k weights (where applicable) and have their
final layer replaced for `num_classes` outputs.
"""

from typing import Literal

import torch.nn as nn
from torchvision import models

from .vit import VisionTransformer, load_torchvision_vit_b16

Arch = Literal["efficientnet_b0", "vit_b_16", "vit_b_16_custom"]


def build_model(arch: Arch, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if arch == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        return model

    if arch == "vit_b_16_custom":
        # Build the custom ViT with our num_classes from the start. The
        # weight loader skips the head if the shape doesn't match, so the
        # classifier stays freshly initialized — same setup as the
        # torchvision branch above.
        model = VisionTransformer(num_classes=num_classes)
        if pretrained:
            load_torchvision_vit_b16(model)
        return model

    raise ValueError(
        f"Unknown arch: {arch!r}. "
        "Choose 'efficientnet_b0', 'vit_b_16', or 'vit_b_16_custom'."
    )
