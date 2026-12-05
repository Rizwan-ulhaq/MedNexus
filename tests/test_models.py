"""Forward-pass and shape tests for the model modules."""
import numpy as np
import torch

from mednexus.data.ecg_data import N_TABULAR
from mednexus.models.ecg_encoder import ECGAutoencoder, ECGEncoder
from mednexus.models.fusion import ECGClassifier, FusionClassifier, TabularClassifier
from mednexus.models.imaging import CompactCNN, HybridImagingNet


def test_ecg_encoder_shapes():
    enc = ECGEncoder()
    x = torch.randn(2, 12, 500)
    emb, seq = enc(x, return_sequence=True)
    assert emb.shape == (2, 128)
    assert seq.shape[0] == 2 and seq.shape[2] == 128


def test_ecg_autoencoder_reconstruction_shape():
    enc = ECGEncoder()
    ae = ECGAutoencoder(enc, signal_length=500)
    x = torch.randn(2, 12, 500)
    assert ae(x).shape == x.shape


def test_ecg_classifier_forward():
    model = ECGClassifier(5)
    logits = model(torch.randn(3, 12, 500), None)
    assert logits.shape == (3, 5)


def test_tabular_classifier_forward():
    model = TabularClassifier(N_TABULAR, 5)
    logits = model(None, torch.randn(3, N_TABULAR))
    assert logits.shape == (3, 5)


def test_fusion_classifier_forward():
    model = FusionClassifier(N_TABULAR, 5)
    logits = model(torch.randn(3, 12, 500), torch.randn(3, N_TABULAR))
    assert logits.shape == (3, 5)


def test_hybrid_imaging_2d_forward():
    model = HybridImagingNet(2, (28, 28), 2)
    logits = model(torch.rand(2, 1, 28, 28))
    assert logits.shape == (2, 2)
    assert model.last_feature_map is not None


def test_hybrid_imaging_3d_forward():
    model = HybridImagingNet(3, (28, 28, 28), 2)
    logits = model(torch.rand(1, 1, 28, 28, 28))
    assert logits.shape == (1, 2)


def test_compact_cnn_forward():
    model = CompactCNN(2, 4)
    assert model(torch.rand(2, 1, 28, 28)).shape == (2, 4)
    model3d = CompactCNN(3, 2)
    assert model3d(torch.rand(1, 1, 28, 28, 28)).shape == (1, 2)
