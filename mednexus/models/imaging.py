"""Imaging models: a hybrid CNN-Transformer encoder and convolutional
baselines, for planar (2D) images and volumetric (3D) scans.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv(spatial_dims: int):
    return nn.Conv2d if spatial_dims == 2 else nn.Conv3d


def _norm(spatial_dims: int, ch: int):
    return nn.BatchNorm2d(ch) if spatial_dims == 2 else nn.BatchNorm3d(ch)


def _pool(spatial_dims: int):
    return nn.AdaptiveAvgPool2d(1) if spatial_dims == 2 else nn.AdaptiveAvgPool3d(1)


class ConvStem(nn.Module):
    """Two strided convolution blocks; output is kept for heatmaps."""

    def __init__(self, spatial_dims: int, in_channels: int = 1, width: int = 32):
        super().__init__()
        conv = _conv(spatial_dims)
        self.block1 = nn.Sequential(
            conv(in_channels, width, 3, stride=2, padding=1),
            _norm(spatial_dims, width), nn.GELU(),
        )
        self.block2 = nn.Sequential(
            conv(width, width * 2, 3, stride=2, padding=1),
            _norm(spatial_dims, width * 2), nn.GELU(),
        )
        self.out_channels = width * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(x))


class HybridImagingNet(nn.Module):
    """Convolutional stem tokenised into a transformer encoder.

    The final stem feature map is retained on ``last_feature_map`` during
    the forward pass so explanation methods can use it.
    """

    def __init__(self, spatial_dims: int, input_shape: tuple, n_classes: int,
                 embed_dim: int = 128, depth: int = 2, num_heads: int = 4,
                 dropout: float = 0.2, width: int = 32):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.stem = ConvStem(spatial_dims, 1, width)
        reduced = tuple(s // 4 for s in input_shape)
        n_tokens = 1
        for s in reduced:
            n_tokens *= s
        self.token_proj = nn.Linear(self.stem.out_channels, embed_dim)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, n_classes)
        self.last_feature_map: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.stem(x)
        self.last_feature_map = feats
        b, c = feats.shape[0], feats.shape[1]
        tokens = feats.reshape(b, c, -1).transpose(1, 2)      # (B, T, C)
        tokens = self.token_proj(tokens) + self.pos
        encoded = self.transformer(tokens)
        pooled = self.drop(encoded.mean(dim=1))
        return self.head(pooled)


class CompactCNN(nn.Module):
    """Convolutional baseline with the same stem width progression."""

    def __init__(self, spatial_dims: int, n_classes: int, width: int = 32,
                 dropout: float = 0.2):
        super().__init__()
        conv = _conv(spatial_dims)
        self.features = nn.Sequential(
            conv(1, width, 3, stride=2, padding=1), _norm(spatial_dims, width), nn.GELU(),
            conv(width, width * 2, 3, stride=2, padding=1), _norm(spatial_dims, width * 2), nn.GELU(),
            conv(width * 2, width * 4, 3, padding=1), _norm(spatial_dims, width * 4), nn.GELU(),
        )
        self.pool = _pool(spatial_dims)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(width * 4, n_classes)
        self.last_feature_map: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        self.last_feature_map = feats
        pooled = self.pool(feats).flatten(1)
        return self.head(self.drop(pooled))


def resnet_baseline(n_classes: int) -> nn.Module:
    """ResNet-18 adapted to single-channel input (planar images only)."""
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model
