"""Vision Transformer (ViT-B/16) from scratch.

Reimplementation of the original ViT (Dosovitskiy et al., 2020) using only
`nn.Linear`, `nn.LayerNorm` and `nn.Conv2d` — no `nn.MultiheadAttention`,
no `nn.TransformerEncoderLayer`. The point is twofold:

1. Make every piece of the architecture visible in one file (patch embed,
   QKV attention, the pre-norm residual stream, the 4x MLP block, the
   CLS token, the learned positional embedding).
2. Keep the parameter shapes identical to `torchvision.models.vit_b_16`
   so the same ImageNet-1k pretrained weights can be loaded in without
   any re-initialization. The end-to-end logit parity with torchvision
   is checked in `tests/test_vit.py`.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn

# ViT-B/16 hyperparameters, fixed by the architecture.
EMBED_DIM = 768
NUM_HEADS = 12
NUM_LAYERS = 12
MLP_RATIO = 4
PATCH_SIZE = 16
IMAGE_SIZE = 224
DROPOUT = 0.0
ATTN_DROPOUT = 0.0


class PatchEmbed(nn.Module):
    """Image → sequence of patch embeddings via a strided conv.

    A Conv2d with kernel=stride=P is equivalent to splitting the image
    into non-overlapping P×P patches, flattening each one, and projecting
    it through a single Linear. Implementing it as a conv saves the
    explicit unfold/reshape/Linear chain and matches torchvision's
    `conv_proj` layout, which is what makes the weight transfer trivial.
    """

    def __init__(self, image_size: int = IMAGE_SIZE, patch_size: int = PATCH_SIZE,
                 in_channels: int = 3, embed_dim: int = EMBED_DIM):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} must be a multiple of patch_size {patch_size}")
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) → (B, D, H/P, W/P) → (B, N, D) with N = (H/P)*(W/P).
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Standard scaled-dot-product MHSA with a fused QKV projection.

    The QKV are computed as a single (D → 3D) Linear and then split, which
    is the layout torchvision uses (`in_proj_weight` of shape (3D, D)).
    Keeping it fused makes the state-dict translation a 3-way split rather
    than a key-by-key remap.
    """

    def __init__(self, dim: int = EMBED_DIM, num_heads: int = NUM_HEADS,
                 attn_dropout: float = ATTN_DROPOUT, proj_dropout: float = DROPOUT):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        # (B, N, 3, H, d_h) → (3, B, H, N, d_h)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # (B, H, N, N)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # (B, H, N, d_h) → (B, N, D)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj_drop(self.proj(out))
        return out


class MLP(nn.Module):
    """Two-layer MLP with GELU, used in the second sublayer of every block."""

    def __init__(self, dim: int = EMBED_DIM, hidden: int = EMBED_DIM * MLP_RATIO,
                 dropout: float = DROPOUT):
        super().__init__()
        # Indices 0 and 3 here mirror torchvision's `mlp.0` and `mlp.3` keys;
        # this is what lets the weight loader just copy by name.
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """Pre-LN transformer block: LN → MHSA + skip → LN → MLP + skip."""

    def __init__(self, dim: int = EMBED_DIM, num_heads: int = NUM_HEADS,
                 mlp_ratio: int = MLP_RATIO, dropout: float = DROPOUT,
                 attn_dropout: float = ATTN_DROPOUT):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_dropout, dropout)
        self.ln_2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, dim * mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class VisionTransformer(nn.Module):
    """ViT-B/16 (or compatible). Defaults match torchvision's vit_b_16."""

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        in_channels: int = 3,
        num_classes: int = 1000,
        embed_dim: int = EMBED_DIM,
        depth: int = NUM_LAYERS,
        num_heads: int = NUM_HEADS,
        mlp_ratio: int = MLP_RATIO,
        dropout: float = DROPOUT,
        attn_dropout: float = ATTN_DROPOUT,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, attn_dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 3, H, W) → (B, N, D)
        x = self.patch_embed(x)
        B = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0]  # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


# ---------------------------------------------------------------------------
# Weight loading from torchvision
# ---------------------------------------------------------------------------

def _remap_torchvision_state_dict(tv_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Translate a torchvision vit_b_16 state dict into ours.

    Both implementations are the same architecture; only the key names
    differ. The qkv projection is already fused in torchvision
    (`in_proj_weight`/`in_proj_bias` of shape `(3D, D)` and `(3D,)`), so
    nothing has to be reshaped — just renamed.
    """
    out: dict[str, torch.Tensor] = OrderedDict()
    out["patch_embed.proj.weight"] = tv_sd["conv_proj.weight"]
    out["patch_embed.proj.bias"] = tv_sd["conv_proj.bias"]
    out["cls_token"] = tv_sd["class_token"]
    out["pos_embed"] = tv_sd["encoder.pos_embedding"]
    out["norm.weight"] = tv_sd["encoder.ln.weight"]
    out["norm.bias"] = tv_sd["encoder.ln.bias"]

    # Heads may be (1000,) (ImageNet) or any other num_classes; copy if
    # shapes match, otherwise leave the freshly initialized head alone.
    if "heads.head.weight" in tv_sd:
        out["head.weight"] = tv_sd["heads.head.weight"]
        out["head.bias"] = tv_sd["heads.head.bias"]

    for i in range(NUM_LAYERS):
        src = f"encoder.layers.encoder_layer_{i}"
        dst = f"blocks.{i}"
        out[f"{dst}.ln_1.weight"] = tv_sd[f"{src}.ln_1.weight"]
        out[f"{dst}.ln_1.bias"] = tv_sd[f"{src}.ln_1.bias"]
        out[f"{dst}.attn.qkv.weight"] = tv_sd[f"{src}.self_attention.in_proj_weight"]
        out[f"{dst}.attn.qkv.bias"] = tv_sd[f"{src}.self_attention.in_proj_bias"]
        out[f"{dst}.attn.proj.weight"] = tv_sd[f"{src}.self_attention.out_proj.weight"]
        out[f"{dst}.attn.proj.bias"] = tv_sd[f"{src}.self_attention.out_proj.bias"]
        out[f"{dst}.ln_2.weight"] = tv_sd[f"{src}.ln_2.weight"]
        out[f"{dst}.ln_2.bias"] = tv_sd[f"{src}.ln_2.bias"]
        out[f"{dst}.mlp.fc1.weight"] = tv_sd[f"{src}.mlp.0.weight"]
        out[f"{dst}.mlp.fc1.bias"] = tv_sd[f"{src}.mlp.0.bias"]
        out[f"{dst}.mlp.fc2.weight"] = tv_sd[f"{src}.mlp.3.weight"]
        out[f"{dst}.mlp.fc2.bias"] = tv_sd[f"{src}.mlp.3.bias"]
    return out


def load_torchvision_vit_b16(
    model: VisionTransformer,
    tv_state_dict: dict[str, torch.Tensor] | None = None,
) -> VisionTransformer:
    """Load torchvision ImageNet weights into the custom ViT.

    If `tv_state_dict` is None, the torchvision pretrained weights are
    downloaded on the fly. This is the path used by `build_model` so the
    "custom ViT" entry in the results table starts from the same
    initialization as the torchvision baseline.
    """
    if tv_state_dict is None:
        from torchvision import models  # local import keeps tests light
        tv = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        tv_state_dict = tv.state_dict()

    sd = _remap_torchvision_state_dict(tv_state_dict)

    # If our head is sized differently from ImageNet's 1000, just skip it.
    if "head.weight" in sd and sd["head.weight"].shape != model.head.weight.shape:
        del sd["head.weight"], sd["head.bias"]

    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Only the head should be allowed to mismatch.
    allowed_missing = {"head.weight", "head.bias"}
    leftover = set(missing) - allowed_missing
    if leftover or unexpected:
        raise RuntimeError(
            f"state-dict mismatch — missing: {sorted(leftover)}, unexpected: {unexpected}"
        )
    return model


def vit_b_16(num_classes: int = 1000, pretrained: bool = True) -> VisionTransformer:
    """Constructor convenience matching the torchvision API."""
    model = VisionTransformer(num_classes=num_classes)
    if pretrained:
        load_torchvision_vit_b16(model)
    return model


__all__ = [
    "PatchEmbed",
    "MultiHeadSelfAttention",
    "MLP",
    "TransformerBlock",
    "VisionTransformer",
    "vit_b_16",
    "load_torchvision_vit_b16",
]
