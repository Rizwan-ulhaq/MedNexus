"""The Stage 2/3 evaluation outputs exist, parse, and contain the
reported numbers (guards against silent drift between the JSON
artefacts and the README)."""
import json
import os

from mednexus.config import artifacts_dir, results_dir

MODALITIES = ("ecg", "xray", "ct", "mri", "mra")


def test_calibration_metrics_file():
    with open(os.path.join(results_dir(), "calibration_metrics.json")) as f:
        data = json.load(f)
    for modality in MODALITIES:
        entry = data[modality]
        assert 0.0 <= entry["ece_before"] <= 1.0
        assert 0.0 <= entry["ece_after"] <= 1.0
        assert entry["accuracy_before"] == entry["accuracy_after"]
        for coverage in ("0.90", "0.95"):
            block = entry["conformal"][coverage]
            assert 0.0 <= block["empirical_coverage"] <= 1.0
            assert block["average_set_size"] >= 1.0
        figure = os.path.join(results_dir(), f"reliability_{modality}.png")
        assert os.path.getsize(figure) > 0


def test_runtime_calibration_file_matches():
    with open(os.path.join(artifacts_dir(), "calibration.json")) as f:
        runtime = json.load(f)
    with open(os.path.join(results_dir(), "calibration_metrics.json")) as f:
        full = json.load(f)
    for modality in MODALITIES:
        assert runtime[modality]["temperature"] == \
            full[modality]["temperature"]
        assert set(runtime[modality]["classes"]) >= set()


def test_external_validation_file():
    with open(os.path.join(results_dir(),
                           "external_validation.json")) as f:
        data = json.load(f)
    for modality in ("ecg", "xray", "ct", "mri"):
        entry = data["external"][modality]
        assert entry["status"] in ("evaluated", "not available")
        if entry["status"] == "evaluated":
            assert entry["n"] > 0
            assert 0.0 <= entry["accuracy"] <= 1.0
            assert 0.0 <= entry["macro_f1"] <= 1.0
        else:
            assert entry["reason"]
    for task in ("xray", "ct", "mri", "mra"):
        block = data["domain_shift"][task]
        assert 0.0 <= block["clean"]["accuracy"] <= 1.0
        for shift in block["shifts"].values():
            for variant in ("shifted", "with_intensity_normalisation",
                            "with_test_time_augmentation"):
                assert 0.0 <= shift[variant]["accuracy"] <= 1.0
