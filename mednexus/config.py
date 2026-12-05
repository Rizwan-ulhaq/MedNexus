"""Central configuration for MedNexus.

All paths are resolved relative to a configurable data directory so the
same code runs against any prepared data layout. Set the environment
variable MEDNEXUS_DATA_DIR to point at the data directory; the default is
a sibling folder named ``mednexus_data``.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field, asdict

import numpy as np


def default_data_dir() -> str:
    env = os.environ.get("MEDNEXUS_DATA_DIR")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "mednexus_data"))


def project_root() -> str:
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def artifacts_dir() -> str:
    return os.path.join(project_root(), "artifacts")


def results_dir() -> str:
    return os.path.join(project_root(), "results")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


@dataclass
class ECGConfig:
    seed: int = 42
    signal_length: int = 500          # samples per lead after downsampling
    n_leads: int = 12
    conv_channels: int = 48
    hidden_size: int = 128
    embed_dim: int = 128
    dropout: float = 0.3
    batch_size: int = 64
    ae_epochs: int = 3
    epochs: int = 14
    lr: float = 1e-3
    weight_decay: float = 1e-4
    mc_samples: int = 30

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


@dataclass
class ImagingConfig:
    seed: int = 42
    embed_dim: int = 128
    depth: int = 2
    num_heads: int = 4
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-4
    mc_samples: int = 30

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


@dataclass
class FederatedConfig:
    seed: int = 42
    n_clients: int = 3
    rounds: int = 4
    local_epochs: int = 1
    subset_size: int = 1800
    batch_size: int = 64
    lr: float = 1e-3

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
