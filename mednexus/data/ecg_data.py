"""ECG record loading.

Records are read from a configurable data directory containing a
``metadata.csv`` with one row per record (record id, signal path, age,
sex, diagnostic category, split) alongside the signal files themselves.
Signals are 12-lead recordings stored in a standard waveform format and
read with the ``wfdb`` library.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TARGET_LEN = 500  # samples per lead after downsampling


def load_metadata(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "metadata.csv")
    df = pd.read_csv(path)
    return df


def class_names(df: pd.DataFrame) -> list[str]:
    return sorted(df["label"].unique().tolist())


def read_signal(data_dir: str, rel_path: str, target_len: int = TARGET_LEN) -> np.ndarray:
    """Read one record and return a float32 array of shape (12, target_len)."""
    import wfdb

    full = os.path.join(data_dir, rel_path)
    record = wfdb.rdrecord(full)
    sig = np.asarray(record.p_signal, dtype=np.float32).T  # (leads, samples)
    if sig.shape[0] != 12:  # keep the first 12 leads if more are stored
        sig = sig[:12]
    # Downsample (or trim/pad) to the target length.
    if sig.shape[1] > target_len:
        factor = sig.shape[1] // target_len
        sig = sig[:, : factor * target_len].reshape(12, target_len, factor).mean(axis=2)
    elif sig.shape[1] < target_len:
        pad = target_len - sig.shape[1]
        sig = np.pad(sig, ((0, 0), (0, pad)))
    return sig.astype(np.float32)


def signal_features(raw: np.ndarray) -> np.ndarray:
    """Per-lead dispersion statistics computed from the raw signal."""
    std = raw.std(axis=1)
    rng = raw.max(axis=1) - raw.min(axis=1)
    return np.concatenate([std, rng]).astype(np.float32)


def tabular_features(age: float, sex: float, raw: np.ndarray) -> np.ndarray:
    """Tabular feature vector: demographics plus signal statistics."""
    age = 60.0 if (age is None or (isinstance(age, float) and np.isnan(age))) else float(age)
    feats = np.concatenate(
        [np.array([age / 100.0, float(sex)], dtype=np.float32), signal_features(raw)]
    )
    return feats


N_TABULAR = 26  # 2 demographic + 12 lead std + 12 lead range


@dataclass
class ECGSplit:
    signals: np.ndarray   # (N, 12, L) z-scored per record
    tabular: np.ndarray   # (N, N_TABULAR)
    labels: np.ndarray    # (N,)
    record_ids: np.ndarray


def load_split(data_dir: str, split: str, classes: list[str],
               target_len: int = TARGET_LEN, limit: int | None = None) -> ECGSplit:
    df = load_metadata(data_dir)
    df = df[df["split"] == split].reset_index(drop=True)
    if limit is not None and len(df) > limit:
        df = df.sample(n=limit, random_state=42).reset_index(drop=True)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    signals, tabular, labels, ids = [], [], [], []
    for _, row in df.iterrows():
        raw = read_signal(data_dir, row["signal_path"], target_len)
        tabular.append(tabular_features(row["age"], row["sex"], raw))
        # Per-record, per-lead z-score normalisation for the signal branch.
        mean = raw.mean(axis=1, keepdims=True)
        std = raw.std(axis=1, keepdims=True) + 1e-6
        signals.append((raw - mean) / std)
        labels.append(label_to_idx[row["label"]])
        ids.append(int(row["record_id"]))
    return ECGSplit(
        signals=np.stack(signals),
        tabular=np.stack(tabular),
        labels=np.array(labels, dtype=np.int64),
        record_ids=np.array(ids),
    )


class ECGDataset(Dataset):
    def __init__(self, split_data: ECGSplit):
        self.data = split_data

    def __len__(self) -> int:
        return len(self.data.labels)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.data.signals[idx]),
            torch.from_numpy(self.data.tabular[idx]),
            int(self.data.labels[idx]),
        )
