"""Data pipeline shape tests and prediction-format tests."""
import numpy as np
import torch

from mednexus.data.ecg_data import (N_TABULAR, signal_features,
                                    tabular_features)
from mednexus.data.imaging_data import ImagingDataset
from mednexus.models.fusion import FusionClassifier
from mednexus.predict import mc_predict


def test_tabular_feature_width():
    raw = np.random.randn(12, 1000).astype(np.float32)
    feats = tabular_features(55.0, 1, raw)
    assert feats.shape == (N_TABULAR,)
    assert signal_features(raw).shape == (24,)


def test_imaging_dataset_2d():
    images = np.random.randint(0, 255, size=(4, 28, 28), dtype=np.uint8)
    labels = np.array([0, 1, 0, 1])
    ds = ImagingDataset(images, labels)
    x, y = ds[0]
    assert x.shape == (1, 28, 28)
    assert x.dtype == torch.float32
    assert y in (0, 1)


def test_imaging_dataset_3d():
    images = np.random.randint(0, 255, size=(2, 28, 28, 28), dtype=np.uint8)
    labels = np.array([0, 1])
    ds = ImagingDataset(images, labels)
    x, _ = ds[0]
    assert x.shape == (1, 28, 28, 28)


def test_mc_predict_format():
    model = FusionClassifier(N_TABULAR, 5)
    result = mc_predict(
        model,
        (torch.randn(1, 12, 500), torch.randn(1, N_TABULAR)),
        n_samples=5,
        class_names=["A", "B", "C", "D", "E"],
    )
    assert set(result) >= {"predicted_index", "predicted_class", "confidence",
                           "uncertainty_entropy", "probabilities", "probability_std"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["predicted_class"] in ["A", "B", "C", "D", "E"]
