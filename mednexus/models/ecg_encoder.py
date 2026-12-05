"""ECG signal encoder: convolutional front-end, recurrent encoder with
attention pooling, plus an autoencoder wrapper used for pretraining.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionPool(nn.Module):
    """Learns a weighted average over the time axis."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(seq).squeeze(-1), dim=1)  # (B, T)
        pooled = torch.einsum("bt,btd->bd", weights, seq)
        return pooled, weights


class ECGEncoder(nn.Module):
    """Maps a (B, 12, L) signal to a fixed embedding and a sequence of
    per-timestep features used by the fusion layer."""

    def __init__(self, n_leads: int = 12, conv_channels: int = 48,
                 hidden_size: int = 128, embed_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.front = nn.Sequential(
            ConvBlock(n_leads, conv_channels, kernel=7, stride=2),
            ConvBlock(conv_channels, conv_channels, kernel=5, stride=2),
            ConvBlock(conv_channels, hidden_size, kernel=5, stride=2),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=1,
                          batch_first=True, dropout=0.0)
        self.pool = AttentionPool(hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_proj = nn.Linear(hidden_size, embed_dim)
        self.hidden_size = hidden_size
        self.embed_dim = embed_dim

    def sequence(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.front(x)                    # (B, H, T')
        seq, _ = self.gru(feats.transpose(1, 2))  # (B, T', H)
        return seq

    def forward(self, x: torch.Tensor, return_sequence: bool = False):
        seq = self.sequence(x)
        pooled, _ = self.pool(seq)
        emb = self.proj(pooled)
        if return_sequence:
            return emb, self.seq_proj(seq)
        return emb


class ECGAutoencoder(nn.Module):
    """Reconstruction wrapper around ECGEncoder for pretraining."""

    def __init__(self, encoder: ECGEncoder, n_leads: int = 12, signal_length: int = 500):
        super().__init__()
        self.encoder = encoder
        self.signal_length = signal_length
        self.to_signal = nn.Conv1d(encoder.hidden_size, n_leads, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.encoder.sequence(x)                 # (B, T', H)
        rec = self.to_signal(seq.transpose(1, 2))      # (B, 12, T')
        rec = nn.functional.interpolate(rec, size=self.signal_length, mode="linear",
                                        align_corners=False)
        return rec
