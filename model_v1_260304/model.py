"""
model.py — Antigravity Face Verification
Phase 3: ResNet-18 backbone + 512-d L2-normalised embedding head

Architecture:
    ResNet-18 (pretrained ImageNet, fc stripped)
    → AdaptiveAvgPool2d(1,1) → Flatten
    → Linear(512, 512) → BatchNorm1d(512) → ReLU
    → Linear(512, EMBED_DIM)
    → L2Normalize()
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights

from . import config as cfg


# ── L2 Normalisation ───────────────────────────────────────────────────────────

class L2Normalize(nn.Module):
    """Normalises each row to unit L2 norm. Safe (eps-guarded)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=1)


# ── Embedding Head ─────────────────────────────────────────────────────────────

class EmbeddingHead(nn.Sequential):
    """
    Two-layer projection head with BN and ReLU.
    Input: 512-d ResNet feature vector
    Output: EMBED_DIM-d unit-norm vector
    """

    def __init__(self, in_features: int = 512, embed_dim: int = cfg.EMBED_DIM) -> None:
        super().__init__(
            nn.Linear(in_features, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim, bias=False),
            L2Normalize(),
        )


# ── Main Model ─────────────────────────────────────────────────────────────────

class EmbeddingNet(nn.Module):
    """
    ResNet-18 backbone with a custom embedding head.

    Usage:
        model = EmbeddingNet()
        embeddings = model(imgs)          # (B, EMBED_DIM), L2 normalised
        embedding  = model.embed(img)     # single image or batch, same result
    """

    def __init__(
        self,
        embed_dim: int = cfg.EMBED_DIM,
        pretrained: bool = True,
        freeze_bn: bool = False,
    ) -> None:
        super().__init__()

        backbone = models.resnet18(
            weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        in_features = backbone.fc.in_features   # 512 for ResNet-18
        backbone.fc = nn.Identity()             # strip classification head

        self.backbone = backbone
        self.head = EmbeddingHead(in_features, embed_dim)

        if freeze_bn:
            self._freeze_bn()

    def _freeze_bn(self) -> None:
        """Freeze all BatchNorm layers in the backbone (useful for small batches)."""
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)     # (B, 512)
        return self.head(features)      # (B, EMBED_DIM), unit-norm

    @torch.no_grad()
    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convenience inference method — handles single image or batch.
        Always returns unit-norm embeddings, no grad.
        """
        self.eval()
        if imgs.ndim == 3:
            imgs = imgs.unsqueeze(0)
        return self(imgs)


# ── Parameter Counts ───────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    model = EmbeddingNet()
    counts = count_parameters(model)
    print(f"Parameters — total: {counts['total']:,}  |  trainable: {counts['trainable']:,}")

    dummy = torch.randn(4, 3, 112, 112)
    out = model(dummy)
    print(f"Output shape : {out.shape}")
    print(f"L2 norms     : {out.norm(dim=1)}")  # should all be ≈ 1.0
    assert out.shape == (4, cfg.EMBED_DIM)
    assert (out.norm(dim=1) - 1.0).abs().max() < 1e-5, "L2 norm check failed!"
    print("✓ All assertions passed.")
