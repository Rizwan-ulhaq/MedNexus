"""Calibration and conformal evaluation for every deployed model.

For each modality, the Monte Carlo Dropout mean probabilities (the
predictive distribution the platform displays) are collected on the
validation and held-out test splits. A temperature is fitted on the
validation split; calibration error, Brier score and negative
log-likelihood are reported on the test split before and after scaling.
Split-conformal cutoffs at 90% and 95% target coverage are derived from
the calibrated validation probabilities and evaluated on the test split.

Outputs: ``results/calibration_metrics.json`` (full detail),
``results/reliability_<task>.png`` (reliability diagrams), and
``artifacts/calibration.json`` (the compact runtime file the web layer
loads: one temperature and two conformal cutoffs per modality).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from .calibration import (brier_score, conformal_cutoff,
                          conformal_evaluation, expected_calibration_error,
                          fit_temperature, negative_log_likelihood,
                          reliability_curve, temperature_scale)
from .config import artifacts_dir, default_data_dir, results_dir, set_seed
from .data.ecg_data import class_names, load_metadata, load_split
from .data.imaging_data import ImagingDataset, load_imaging_split, task_classes
from .models.fusion import FusionClassifier
from .models.imaging import HybridImagingNet, resnet_baseline
from .predict import enable_dropout_only


def load_imaging_artifact(task: str):
    """Load an imaging artifact, honouring the architecture recorded in
    the checkpoint (hybrid CNN-Transformer unless an ``arch`` field says
    otherwise). Returns (model, checkpoint)."""
    path = os.path.join(artifacts_dir(), f"imaging_{task}_hybrid.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") == "resnet18":
        model = resnet_baseline(len(ckpt["classes"]))
    else:
        cfg = ckpt["config"]
        model = HybridImagingNet(
            ckpt["spatial_dims"], tuple(ckpt["input_shape"]),
            len(ckpt["classes"]), embed_dim=cfg["embed_dim"],
            depth=cfg["depth"], num_heads=cfg["num_heads"],
            dropout=cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt

MC_SAMPLES = 30
COVERAGES = (0.90, 0.95)

# Split limits mirror the training protocol (see mednexus.train): the
# CT task trains and evaluates on fixed-seed subsets of its full splits.
IMAGING_LIMITS = {
    "xray": (None, None),
    "ct": (1000, 2000),
    "mri": (None, None),
    "mra": (None, None),
}


@torch.no_grad()
def _mc_mean_probs(model, batches, n_samples: int = MC_SAMPLES) -> np.ndarray:
    """Mean softmax probabilities over stochastic forward passes."""
    enable_dropout_only(model)
    collected = []
    for inputs in batches:
        total = None
        for _ in range(n_samples):
            logits = model(*inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            total = probs if total is None else total + probs
        collected.append(total / n_samples)
    return np.concatenate(collected)


def _ecg_probs(data_dir: str):
    import torch as _torch  # local alias keeps the loader code readable

    cfg_path = os.path.join(artifacts_dir(), "ecg_fusion.pt")
    ckpt = _torch.load(cfg_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    classes = ckpt["classes"]
    model = FusionClassifier(
        26, len(classes), embed_dim=cfg["embed_dim"], dropout=cfg["dropout"],
        n_leads=cfg["n_leads"], conv_channels=cfg["conv_channels"],
        hidden_size=cfg["hidden_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = np.load(os.path.join(artifacts_dir(), "ecg_tabular_scaler.npz"))
    mu, sd = scaler["mean"], scaler["std"]
    meta_classes = class_names(load_metadata(data_dir))
    out = {}
    for split in ("val", "test"):
        data = load_split(data_dir, split, meta_classes)
        tabular = ((data.tabular - mu) / sd).astype(np.float32)
        batches = []
        for i in range(0, len(data.labels), 64):
            batches.append((
                _torch.tensor(data.signals[i:i + 64], dtype=_torch.float32),
                _torch.tensor(tabular[i:i + 64], dtype=_torch.float32)))
        probs = _mc_mean_probs(model, batches)
        out[split] = (probs, data.labels)
    return classes, out


def _imaging_probs(data_dir: str, task: str):
    model, ckpt = load_imaging_artifact(task)
    classes = task_classes(data_dir, task)
    val_limit, test_limit = IMAGING_LIMITS[task]
    out = {}
    for split, limit in (("val", val_limit), ("test", test_limit)):
        images, labels = load_imaging_split(data_dir, task, split,
                                            limit=limit, seed=42)
        loader = DataLoader(ImagingDataset(images, labels), batch_size=32)
        batches = [(batch[0],) for batch in loader]
        probs = _mc_mean_probs(model, batches)
        out[split] = (probs, labels)
    return classes, out


def _reliability_figure(task: str, raw_probs, labels, cal_probs,
                        path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    for probs, name in ((raw_probs, "Before scaling"),
                        (cal_probs, "After temperature scaling")):
        curve = reliability_curve(probs, labels)
        if curve:
            xs, ys, _ = zip(*curve)
            ax.plot(xs, ys, "o-", label=name)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability — {task}")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate_modality(modality: str, classes: list[str], splits: dict,
                      figure_path: str | None) -> tuple[dict, dict]:
    val_probs, val_labels = splits["val"]
    test_probs, test_labels = splits["test"]
    temperature = fit_temperature(val_probs, val_labels)
    val_cal = temperature_scale(val_probs, temperature)
    test_cal = temperature_scale(test_probs, temperature)

    entry = {
        "classes": classes,
        "n_validation": int(len(val_labels)),
        "n_test": int(len(test_labels)),
        "temperature": round(float(temperature), 4),
        "accuracy_before": float(
            (test_probs.argmax(axis=1) == test_labels).mean()),
        "accuracy_after": float(
            (test_cal.argmax(axis=1) == test_labels).mean()),
        "ece_before": expected_calibration_error(test_probs, test_labels),
        "ece_after": expected_calibration_error(test_cal, test_labels),
        "brier_before": brier_score(test_probs, test_labels),
        "brier_after": brier_score(test_cal, test_labels),
        "nll_before": negative_log_likelihood(test_probs, test_labels),
        "nll_after": negative_log_likelihood(test_cal, test_labels),
        "conformal": {},
    }
    runtime = {"temperature": round(float(temperature), 4),
               "conformal_cutoffs": {}, "classes": classes}
    for coverage in COVERAGES:
        cutoff = conformal_cutoff(val_cal, val_labels, coverage)
        outcome = conformal_evaluation(test_cal, test_labels, cutoff)
        key = f"{coverage:.2f}"
        entry["conformal"][key] = {
            "target_coverage": coverage,
            "cutoff": float(cutoff),
            **outcome,
        }
        runtime["conformal_cutoffs"][key] = float(cutoff)
    if figure_path is not None:
        _reliability_figure(modality, test_probs, test_labels, test_cal,
                            figure_path)
    return entry, runtime


def main(data_dir: str | None = None,
         mri_data_dir: str | None = None) -> dict:
    set_seed(42)
    data_dir = data_dir or default_data_dir()
    os.makedirs(results_dir(), exist_ok=True)
    os.makedirs(artifacts_dir(), exist_ok=True)
    metrics: dict = {}
    runtime: dict = {}

    classes, splits = _ecg_probs(data_dir)
    entry, rt = evaluate_modality(
        "ecg", classes, splits,
        os.path.join(results_dir(), "reliability_ecg.png"))
    metrics["ecg"], runtime["ecg"] = entry, rt
    print("[calibration] ecg:", json.dumps(entry), flush=True)

    for task in ("xray", "ct", "mri", "mra"):
        task_dir = data_dir
        if task == "mri" and mri_data_dir:
            task_dir = mri_data_dir
        classes, splits = _imaging_probs(task_dir, task)
        entry, rt = evaluate_modality(
            task, classes, splits,
            os.path.join(results_dir(), f"reliability_{task}.png"))
        metrics[task], runtime[task] = entry, rt
        print(f"[calibration] {task}:", json.dumps(entry), flush=True)

    with open(os.path.join(results_dir(), "calibration_metrics.json"),
              "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(artifacts_dir(), "calibration.json"), "w") as f:
        json.dump(runtime, f, indent=2)
    return metrics


if __name__ == "__main__":
    main()
