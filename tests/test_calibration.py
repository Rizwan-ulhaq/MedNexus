"""Tests for calibration support: the metric helpers, the runtime
calibration block in the inference layer, and its rendering on the
analysis pages (present and absent)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app, inference  # noqa: E402
from mednexus.calibration import (conformal_cutoff, conformal_evaluation,  # noqa: E402
                                  expected_calibration_error,
                                  fit_temperature, prediction_set,
                                  temperature_scale)


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=str(tmp_path / "test.db"))
    app.config["TESTING"] = True
    return app.test_client()


def login(client, username="khan", password="khan123"):
    return client.post("/login", data={"username": username,
                                       "password": password},
                       follow_redirects=True)


# ----------------------------------------------------------------------
# Metric helpers
# ----------------------------------------------------------------------

def test_temperature_scaling_preserves_argmax_and_accuracy():
    rng = np.random.RandomState(0)
    probs = rng.dirichlet(np.ones(4), size=500)
    labels = probs.argmax(axis=1)
    scaled = temperature_scale(probs, 2.5)
    assert np.allclose(scaled.sum(axis=1), 1.0)
    assert (scaled.argmax(axis=1) == labels).all()


def test_ece_of_perfect_predictor_is_zero():
    labels = np.array([0, 1, 2, 1])
    probs = np.eye(3)[labels]
    assert expected_calibration_error(probs, labels) == 0.0


def test_fit_temperature_moves_towards_one_for_calibrated_probs():
    rng = np.random.RandomState(1)
    logits = rng.normal(0, 1.5, size=(800, 3))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(3, p=row) for row in probs])
    temperature = fit_temperature(probs, labels)
    assert 0.2 < temperature < 5.0


def test_conformal_coverage_on_synthetic_data():
    rng = np.random.RandomState(2)
    cal_probs = rng.dirichlet(np.ones(3) * 2, size=1500)
    cal_labels = np.array([rng.choice(3, p=row) for row in cal_probs])
    test_probs = rng.dirichlet(np.ones(3) * 2, size=1500)
    test_labels = np.array([rng.choice(3, p=row) for row in test_probs])
    cutoff = conformal_cutoff(cal_probs, cal_labels, 0.90)
    outcome = conformal_evaluation(test_probs, test_labels, cutoff)
    # Split-conformal coverage concentrates near the target; allow slack
    # for this finite synthetic sample.
    assert outcome["empirical_coverage"] > 0.84
    assert 1.0 <= outcome["average_set_size"] <= 3.0


def test_prediction_set_never_empty():
    assert prediction_set(np.array([0.4, 0.35, 0.25]), 0.99) == [0]


# ----------------------------------------------------------------------
# Inference-layer integration
# ----------------------------------------------------------------------

FAKE_CALIBRATION = {
    "ecg": {"temperature": 2.0,
            "conformal_cutoffs": {"0.90": 0.05, "0.95": 0.02},
            "classes": []},
    "xray": {"temperature": 1.5,
             "conformal_cutoffs": {"0.90": 0.05, "0.95": 0.02},
             "classes": []},
}


def test_calibration_block_contents(monkeypatch):
    monkeypatch.setattr(inference, "calibration_data",
                        lambda: FAKE_CALIBRATION)
    result = {
        "predicted_index": 0,
        "predicted_class": "Normal",
        "probabilities": {"Normal": 0.9, "Other": 0.1},
    }
    block = inference._calibration_block("ecg", result,
                                         ["Normal", "Other"])
    assert block is not None
    # Temperature 2.0 softens the distribution: confidence drops.
    assert block["confidence"] < 0.9
    # The 0.05 cutoff admits both classes into the 90% set.
    assert block["prediction_set_90"] == ["Normal", "Other"]


def test_calibration_block_absent(monkeypatch):
    monkeypatch.setattr(inference, "calibration_data", lambda: None)
    result = {"predicted_index": 0, "predicted_class": "Normal",
              "probabilities": {"Normal": 0.9, "Other": 0.1}}
    assert inference._calibration_block("ecg", result,
                                        ["Normal", "Other"]) is None


def test_pages_render_calibrated_block(client, monkeypatch):
    monkeypatch.setattr(inference, "calibration_data",
                        lambda: FAKE_CALIBRATION)
    login(client)
    resp = client.get("/analysis/ecg")
    assert resp.status_code == 200
    assert b"Calibrated confidence" in resp.data
    resp = client.get("/analysis/imaging", query_string={"task": "xray"})
    assert resp.status_code == 200
    assert b"Calibrated confidence" in resp.data


def test_pages_without_calibration_render_as_before(client, monkeypatch):
    monkeypatch.setattr(inference, "calibration_data", lambda: None)
    login(client)
    resp = client.get("/analysis/ecg")
    assert resp.status_code == 200
    assert b"Calibrated confidence" not in resp.data
    assert b"Model assessment" in resp.data
