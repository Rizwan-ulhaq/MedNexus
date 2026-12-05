"""Imaging data loading.

Each imaging task lives in its own folder inside the data directory and
stores one ``.npz`` archive per split with two arrays: ``images`` (uint8,
shape ``(N, H, W)`` for planar images or ``(N, D, H, W)`` for volumes)
and ``labels`` (integer class indices). A ``classes.json`` file in the
task folder names the categories. The loader is agnostic to how the
archives were produced.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def task_classes(data_dir: str, task: str) -> list[str]:
    path = os.path.join(data_dir, "imaging", task, "classes.json")
    with open(path) as f:
        return json.load(f)


def load_imaging_split(data_dir: str, task: str, split: str,
                       limit: int | None = None, seed: int = 42):
    path = os.path.join(data_dir, "imaging", task, f"{split}.npz")
    blob = np.load(path)
    images = blob["images"]
    labels = blob["labels"].astype(np.int64)
    if limit is not None and len(labels) > limit:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(labels), size=limit, replace=False)
        idx.sort()
        images, labels = images[idx], labels[idx]
    return images, labels


class ImagingDataset(Dataset):
    """Returns float tensors scaled to [0, 1] with a leading channel."""

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels
        self.is_volume = images.ndim == 4

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx].astype(np.float32) / 255.0
        img = img[None, :, :] if not self.is_volume else img[None, :, :, :]
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.labels[idx])
