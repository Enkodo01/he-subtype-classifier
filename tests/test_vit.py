"""Tests for the custom ViT implementation.

The end-to-end check is forward parity with `torchvision.models.vit_b_16`
when both are initialized from the same state dict. If those logits ever
diverge by more than ~1e-4 in fp32, something in the patch embed / QKV /
position encoding / LN ordering has drifted.

The shape and weight-loader tests run on randomly initialized weights so
they don't need network access; the parity test uses random weights too
(we generate a fake-but-shape-correct torchvision state dict).
"""

from __future__ import annotations

import torch
from torchvision import models

from src.vit import (
    MLP,
    MultiHeadSelfAttention,
    PatchEmbed,
    TransformerBlock,
    VisionTransformer,
    load_torchvision_vit_b16,
)


def test_patch_embed_output_shape():
    pe = PatchEmbed(image_size=224, patch_size=16, embed_dim=768)
    x = torch.randn(2, 3, 224, 224)
    out = pe(x)
    assert out.shape == (2, 14 * 14, 768)


def test_multihead_self_attention_preserves_shape():
    mhsa = MultiHeadSelfAttention(dim=64, num_heads=4)
    x = torch.randn(3, 10, 64)
    assert mhsa(x).shape == (3, 10, 64)


def test_mlp_preserves_shape():
    mlp = MLP(dim=32, hidden=64)
    x = torch.randn(2, 5, 32)
    assert mlp(x).shape == (2, 5, 32)


def test_transformer_block_preserves_shape():
    blk = TransformerBlock(dim=64, num_heads=8, mlp_ratio=2)
    x = torch.randn(2, 17, 64)
    assert blk(x).shape == (2, 17, 64)


def test_vit_forward_output_shape():
    vit = VisionTransformer(num_classes=4)
    x = torch.randn(1, 3, 224, 224)
    assert vit(x).shape == (1, 4)


def test_torchvision_weight_loader_matches_torchvision_forward():
    """Identical weights → identical logits up to fp32 noise."""
    torch.manual_seed(0)
    tv = models.vit_b_16(weights=None).eval()  # no download in CI
    # torchvision sets some parameters to constants (head, class token, LayerNorm,
    # attention biases): add noise to all of them so that each one affects the logits.
    with torch.no_grad():
        for p in tv.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ours = VisionTransformer(num_classes=1000)
    load_torchvision_vit_b16(ours, tv.state_dict())
    ours.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a = tv(x)
        b = ours(x)
    assert a.abs().max() > 1e-2, "logits are all close to zero, the test would be vacuous"
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), \
        f"max abs diff = {(a - b).abs().max().item():.2e}"


def test_load_keeps_classifier_head_when_shape_mismatches():
    """Loading 1000-class ImageNet weights into a 4-class head must not raise."""
    torch.manual_seed(1)
    tv = models.vit_b_16(weights=None)
    ours = VisionTransformer(num_classes=4)
    head_before = ours.head.weight.clone()
    load_torchvision_vit_b16(ours, tv.state_dict())
    # Head should be untouched; everything else should now equal torchvision.
    assert torch.equal(head_before, ours.head.weight)
