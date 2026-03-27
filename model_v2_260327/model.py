"""
optimize/model.py — Optimized Face Verification
Model architecture with ArcFace support.

Changes vs original:
  - Added ArcFaceHead: additive angular margin classification head
    (replaces TripletLoss for better convergence and accuracy)
  - Added freeze_backbone() / unfreeze_backbone() helpers
    (used in train.py for gradual unfreeze strategy)
  - EmbeddingNet: unchanged in structure, but now exports num_features
  - count_parameters: unchanged

References:
  ArcFace: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep
  Face Recognition", CVPR 2019. https://arxiv.org/abs/1801.07698
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from . import config as cfg


# ── L2 Normalisation ──────────────────────────────────────────────────────────

class L2Normalize(nn.Module):
    """Normalises each row to unit L2 norm (eps-guarded)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=1)


# ── Embedding Head ────────────────────────────────────────────────────────────

class EmbeddingHead(nn.Sequential):
    """
    Two-layer projection head: BN + ReLU + Linear → L2 norm.
    Input : in_features-d backbone feature vector
    Output: embed_dim-d unit-norm embedding
    """

    def __init__(self, in_features: int = 512, embed_dim: int = cfg.EMBED_DIM) -> None:
        super().__init__(
            nn.Linear(in_features, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim, bias=False),
            L2Normalize(),
        )


# ── ArcFace Head ──────────────────────────────────────────────────────────────

class ArcFaceHead(nn.Module):
    """
    ArcFace (Additive Angular Margin Loss) classification head.

    Computes logits via:
        logit_i = s * cos(theta_i + m)   for the ground-truth class i
        logit_j = s * cos(theta_j)        for all other classes j

    where theta is the angle between the embedding and the class weight vector.

    This directly optimises the angular/geodesic distance on the hypersphere,
    which is a much stronger signal for verification than Euclidean triplet loss.

    Args:
        embed_dim  : dimensionality of input embeddings (must be L2-normalised)
        num_classes: total number of training identities
        scale      : temperature s (controls logit magnitude, typically 64)
        margin     : additive angular margin m in radians (typically 0.5)

    Usage:
        head = ArcFaceHead(512, num_classes=1000)
        logits = head(embeddings, labels)   # (B, num_classes)
        loss = F.cross_entropy(logits, labels)
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        scale: float = cfg.ARCFACE_SCALE,
        margin: float = cfg.ARCFACE_MARGIN,
    ) -> None:
        super().__init__()
        self.scale  = scale
        self.margin = margin

        # Class weight matrix — normalised in forward pass
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        # Pre-compute margin cosine/sine for efficiency
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        # Safety threshold: cos(pi - m) = -cos(m)
        self.th    = math.cos(math.pi - margin)
        self.mm    = math.sin(math.pi - margin) * margin   # mm = sin(pi-m)*m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (B, embed_dim)  — MUST be L2-normalised
            labels    : (B,)            — integer class indices

        Returns:
            logits    : (B, num_classes) scaled cosine logits with margin
        """
        # Normalise weight vectors
        w = F.normalize(self.weight, p=2, dim=1)        # (num_classes, embed_dim)

        # Cosine similarity: cos(theta) = emb · w^T   (embeddings already unit-norm)
        cos_theta  = embeddings @ w.T                    # (B, num_classes)
        cos_theta  = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # sin(theta) via Pythagoras: sin(theta) = sqrt(1 - cos^2(theta))
        sin_theta  = (1.0 - cos_theta ** 2).sqrt()

        # cos(theta + m) = cos*cos_m - sin*sin_m
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m

        # Numerical stability: if cos(theta) < th = cos(pi-m), use linear approximation
        # to avoid instability when theta + m > pi
        cos_theta_m = torch.where(
            cos_theta > self.th,
            cos_theta_m,
            cos_theta - self.mm,    # linear fallback
        )

        # Build one-hot mask for ground-truth classes
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        # Replace cos(theta) → cos(theta + m) only for GT class
        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta

        return logits * self.scale


# ── Main Embedding Model ──────────────────────────────────────────────────────

class EmbeddingNet(nn.Module):
    """
    Flexible ResNet backbone with a custom L2-normalised embedding head.

    The backbone freeze/unfreeze helpers support a two-phase training strategy:
      Phase 1 (epochs 0..FREEZE_EPOCHS):  only head + ArcFace head trained
      Phase 2 (epochs FREEZE_EPOCHS..N):  full network fine-tuned

    Usage:
        model = EmbeddingNet(backbone_name="resnet50")
        embeddings = model(imgs)                 # (B, EMBED_DIM), L2 normalised
    """

    def __init__(
        self,
        backbone_name: str = cfg.BACKBONE,
        embed_dim: int = cfg.EMBED_DIM,
        pretrained: bool = True,
        freeze_bn: bool = False,
    ) -> None:
        super().__init__()

        if not hasattr(models, backbone_name):
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        get_model_fn = getattr(models, backbone_name)

        weights = None
        if pretrained:
            weight_enum_name = (
                "".join(s.capitalize() for s in backbone_name.split("_"))
                + "_Weights"
            )
            if hasattr(models, weight_enum_name):
                weights = getattr(models, weight_enum_name).DEFAULT

        backbone = get_model_fn(weights=weights)
        self.num_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone  = backbone
        self.head      = EmbeddingHead(self.num_features, embed_dim)

        if freeze_bn:
            self._freeze_bn_layers()

    # ── Backbone Freeze / Unfreeze ─────────────────────────────────────────────

    def freeze_backbone(self) -> None:
        """
        Freeze all backbone parameters.
        Only the embedding head (and optionally ArcFace head) will be trained.
        Useful for warmup phase to protect pretrained weights.
        """
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for full fine-tuning."""
        for p in self.backbone.parameters():
            p.requires_grad_(True)

    def _freeze_bn_layers(self) -> None:
        """Freeze BN statistics in backbone (useful for very small batches)."""
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features   = self.backbone(x)    # (B, num_features)
        embeddings = self.head(features) # (B, EMBED_DIM), unit-norm
        return embeddings

    @torch.no_grad()
    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Inference-only forward. Handles single image or batch.
        Returns unit-norm embeddings without gradient computation.
        """
        self.eval()
        if imgs.ndim == 3:
            imgs = imgs.unsqueeze(0)
        return self(imgs)


# ── Parameter Counter ─────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict[str, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    model = EmbeddingNet()
    counts = count_parameters(model)
    print(f"Parameters — total: {counts['total']:,}  |  trainable: {counts['trainable']:,}")

    dummy = torch.randn(4, 3, 112, 112)
    out = model(dummy)
    print(f"Output shape : {out.shape}")
    print(f"L2 norms     : {out.norm(dim=1)}")
    assert out.shape == (4, cfg.EMBED_DIM)
    assert (out.norm(dim=1) - 1.0).abs().max() < 1e-5, "L2 norm check failed!"

    # Test ArcFace head
    num_classes = 100
    arc = ArcFaceHead(cfg.EMBED_DIM, num_classes)
    labels = torch.randint(0, num_classes, (4,))
    logits = arc(out, labels)
    print(f"ArcFace logits shape : {logits.shape}")   # (4, 100)
    assert logits.shape == (4, num_classes)

    # Test freeze/unfreeze
    model.freeze_backbone()
    frozen = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
    print(f"Frozen backbone params: {frozen:,}")
    model.unfreeze_backbone()
    unfrozen = sum(1 for p in model.backbone.parameters() if p.requires_grad)
    print(f"Unfrozen backbone params: {unfrozen:,}")

    print("✓ All assertions passed.")
