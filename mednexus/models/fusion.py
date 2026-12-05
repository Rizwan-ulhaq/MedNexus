"""Tabular encoder, cross-modal attention fusion and the classifiers
built from them (signal-only, tabular-only, fused)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .ecg_encoder import ECGEncoder


class TabularEncoder(nn.Module):
    def __init__(self, n_features: int, embed_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalAttention(nn.Module):
    """The tabular embedding queries the ECG sequence features; the
    attended context is combined with both branch embeddings."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ecg_emb: torch.Tensor, ecg_seq: torch.Tensor,
                tab_emb: torch.Tensor) -> torch.Tensor:
        query = tab_emb.unsqueeze(1)                       # (B, 1, E)
        context, _ = self.attn(query, ecg_seq, ecg_seq)    # (B, 1, E)
        context = self.norm(context.squeeze(1) + tab_emb)
        combined = torch.cat([ecg_emb, tab_emb, context], dim=1)
        return self.fuse(combined)


class ECGClassifier(nn.Module):
    """Signal-only classifier (also the federated learning model)."""

    def __init__(self, n_classes: int, encoder: ECGEncoder | None = None, **enc_kw):
        super().__init__()
        self.encoder = encoder or ECGEncoder(**enc_kw)
        self.head = nn.Linear(self.encoder.embed_dim, n_classes)

    def forward(self, signal: torch.Tensor, tabular: torch.Tensor | None = None):
        return self.head(self.encoder(signal))


class TabularClassifier(nn.Module):
    def __init__(self, n_features: int, n_classes: int, embed_dim: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.encoder = TabularEncoder(n_features, embed_dim, dropout)
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, signal: torch.Tensor | None, tabular: torch.Tensor):
        return self.head(self.encoder(tabular))


class FusionClassifier(nn.Module):
    """ECG + tabular with cross-modal attention fusion."""

    def __init__(self, n_features: int, n_classes: int, encoder: ECGEncoder | None = None,
                 embed_dim: int = 128, dropout: float = 0.3, **enc_kw):
        super().__init__()
        self.encoder = encoder or ECGEncoder(embed_dim=embed_dim, dropout=dropout, **enc_kw)
        self.tabular = TabularEncoder(n_features, embed_dim, dropout)
        self.fusion = CrossModalAttention(embed_dim, dropout=dropout)
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, signal: torch.Tensor, tabular: torch.Tensor):
        ecg_emb, ecg_seq = self.encoder(signal, return_sequence=True)
        tab_emb = self.tabular(tabular)
        fused = self.fusion(ecg_emb, ecg_seq, tab_emb)
        return self.head(fused)
