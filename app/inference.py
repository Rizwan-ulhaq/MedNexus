"""Inference services for the web layer.

Loads trained model artifacts on first use and exposes the two analysis
services behind the clinical pages: ECG record analysis (prediction,
Monte Carlo Dropout confidence, SHAP tabular factors, trace figure) and
imaging analysis (prediction, confidence, Grad-CAM++ overlay figure).
When artifacts have not been produced yet, the services return None so
pages can show a notice instead of failing.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from mednexus.config import artifacts_dir, default_data_dir  # noqa: E402

_CACHE: dict = {}

# Truthful model identifiers, defined once here: the artifact file that
# produced a result and the architecture version string for the modality.
# Imaging checkpoints record their architecture in an ``arch`` field;
# when present it takes precedence over the default descriptor below.
MODEL_LABELS = {
    "ecg": ("ecg_fusion.pt", "cross-attention fusion v1"),
    "xray": ("imaging_xray_hybrid.pt", "hybrid CNN-Transformer v1"),
    "ct": ("imaging_ct_hybrid.pt", "hybrid CNN-Transformer v1"),
    "mri": ("imaging_mri_hybrid.pt", "hybrid CNN-Transformer v1"),
    "mra": ("imaging_mra_hybrid.pt", "hybrid CNN-Transformer v1"),
}

_ARCH_LABELS = {
    "hybrid_cnn_transformer": "hybrid CNN-Transformer v1",
    "resnet18": "ResNet-18 v1",
}


def model_label(modality: str, arch: str | None = None) -> str:
    filename, descriptor = MODEL_LABELS.get(modality, (modality, modality))
    if arch and arch in _ARCH_LABELS:
        descriptor = _ARCH_LABELS[arch]
    return f"{filename} · {descriptor}"


def calibration_data() -> dict | None:
    """The fitted calibration runtime data (artifacts/calibration.json),
    or None when no calibration has been run. Cached after first read."""
    if "calibration" in _CACHE:
        return _CACHE["calibration"]
    import json

    path = os.path.join(artifacts_dir(), "calibration.json")
    data = None
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:
            data = None
    _CACHE["calibration"] = data
    return data


def _calibration_block(modality: str, result: dict,
                       classes: list[str]) -> dict | None:
    """Calibrated confidence and conformal prediction set for a result.

    Applies the modality's fitted temperature to the result's Monte
    Carlo mean probabilities and derives the 90% conformal prediction
    set. Returns None when no calibration data is available, in which
    case the platform behaves exactly as before."""
    data = calibration_data()
    if not data or modality not in data:
        return None
    entry = data[modality]
    temperature = entry.get("temperature")
    if not temperature:
        return None
    from mednexus.calibration import prediction_set, temperature_scale

    probs = np.array([result["probabilities"][name] for name in classes],
                     dtype=np.float64)
    calibrated = temperature_scale(probs[None, :], float(temperature))[0]
    block = {
        "temperature": float(temperature),
        "confidence": float(calibrated[result["predicted_index"]]),
        "probabilities": {name: float(calibrated[i])
                          for i, name in enumerate(classes)},
        "prediction_set_90": None,
    }
    cutoffs = entry.get("conformal_cutoffs", {})
    if "0.90" in cutoffs:
        members = prediction_set(calibrated, float(cutoffs["0.90"]))
        if len(members) > 1:
            block["prediction_set_90"] = [classes[i] for i in members]
    return block


def _generated_dir() -> str:
    path = os.path.join(os.path.dirname(__file__), "static", "generated")
    os.makedirs(path, exist_ok=True)
    return path


def _load_ecg_models():
    if "ecg" in _CACHE:
        return _CACHE["ecg"]
    import torch

    from mednexus.models.fusion import FusionClassifier, TabularClassifier

    fusion_path = os.path.join(artifacts_dir(), "ecg_fusion.pt")
    tabular_path = os.path.join(artifacts_dir(), "ecg_tabular.pt")
    demo_path = os.path.join(artifacts_dir(), "ecg_demo_record.npz")
    if not (os.path.exists(fusion_path) and os.path.exists(tabular_path)
            and os.path.exists(demo_path)):
        _CACHE["ecg"] = None
        return None
    ckpt = torch.load(fusion_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    classes = ckpt["classes"]
    fusion = FusionClassifier(
        26, len(classes), embed_dim=cfg["embed_dim"], dropout=cfg["dropout"],
        n_leads=cfg["n_leads"], conv_channels=cfg["conv_channels"],
        hidden_size=cfg["hidden_size"])
    fusion.load_state_dict(ckpt["state_dict"])
    fusion.eval()
    tckpt = torch.load(tabular_path, map_location="cpu", weights_only=False)
    tabular = TabularClassifier(26, len(classes), cfg["embed_dim"], cfg["dropout"])
    tabular.load_state_dict(tckpt["state_dict"])
    tabular.eval()
    demo = np.load(demo_path)
    scaler = np.load(os.path.join(artifacts_dir(), "ecg_tabular_scaler.npz"))
    bundle = {"fusion": fusion, "tabular": tabular, "classes": classes,
              "demo": demo, "scaler": scaler}
    _CACHE["ecg"] = bundle
    return bundle


def _plot_ecg(signal: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    fig, axes = plt.subplots(6, 2, figsize=(10, 9), sharex=True)
    for i, ax in enumerate(axes.flat):
        ax.plot(signal[i], linewidth=0.7)
        ax.set_ylabel(lead_names[i], fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("12-lead ECG record under analysis")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ecg_analysis() -> dict | None:
    bundle = _load_ecg_models()
    if bundle is None:
        return None
    import torch

    from mednexus.data.ecg_data import class_names as ecg_class_names
    from mednexus.data.ecg_data import load_metadata, load_split
    from mednexus.explain.shap_tabular import explain_tabular
    from mednexus.predict import mc_predict

    demo = bundle["demo"]
    signal = torch.tensor(demo["signal"][None], dtype=torch.float32)
    tabular = torch.tensor(demo["tabular"][None], dtype=torch.float32)
    result = mc_predict(bundle["fusion"], (signal, tabular), n_samples=30,
                        class_names=bundle["classes"])
    result["true_class"] = bundle["classes"][int(demo["label"])]
    result["record_id"] = int(demo["record_id"])
    result["model_label"] = model_label("ecg")
    result["calibrated"] = _calibration_block("ecg", result,
                                              bundle["classes"])

    # SHAP factors from the tabular branch, against a reference sample of
    # held-out records standardised with the training statistics.
    try:
        data_dir = default_data_dir()
        classes = ecg_class_names(load_metadata(data_dir))
        split = load_split(data_dir, "test", classes, limit=25)
        mu, sd = bundle["scaler"]["mean"], bundle["scaler"]["std"]
        background = ((split.tabular - mu) / sd).astype(np.float32)
        explanation = explain_tabular(bundle["tabular"], demo["tabular"],
                                      background, bundle["classes"], top_k=5)
        result["top_factors"] = explanation["top_factors"]
    except Exception:
        result["top_factors"] = []

    trace_path = os.path.join(_generated_dir(), "ecg_trace.png")
    _plot_ecg(demo["signal"], trace_path)
    result["trace_image"] = "generated/ecg_trace.png"
    return result


def _load_imaging_model(task: str):
    key = f"imaging_{task}"
    if key in _CACHE:
        return _CACHE[key]
    import torch

    from mednexus.models.imaging import HybridImagingNet, resnet_baseline

    path = os.path.join(artifacts_dir(), f"imaging_{task}_hybrid.pt")
    if not os.path.exists(path):
        _CACHE[key] = None
        return None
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
    bundle = {"model": model, "classes": ckpt["classes"],
              "input_shape": ckpt["input_shape"],
              "label": model_label(task, ckpt.get("arch"))}
    _CACHE[key] = bundle
    return bundle


def imaging_analysis(task: str, index: int = 0) -> dict | None:
    bundle = _load_imaging_model(task)
    if bundle is None:
        return None
    import torch
    from PIL import Image

    from mednexus.data.imaging_data import load_imaging_split
    from mednexus.explain.gradcam import GradCAMPlusPlus, overlay_heatmap
    from mednexus.predict import mc_predict

    images, labels = load_imaging_split(default_data_dir(), task, "test")
    index = int(index) % len(labels)
    raw = images[index]
    img = raw.astype(np.float32) / 255.0
    volume = raw.ndim == 3
    tensor = torch.tensor(img[None, None], dtype=torch.float32)
    result = mc_predict(bundle["model"], (tensor,), n_samples=30,
                        class_names=bundle["classes"])
    result["true_class"] = bundle["classes"][int(labels[index])]
    result["index"] = index
    result["n_test"] = int(len(labels))
    result["model_label"] = bundle["label"]
    result["calibrated"] = _calibration_block(task, result,
                                              bundle["classes"])

    slice_img = img[img.shape[0] // 2] if volume else img
    cam_tool = GradCAMPlusPlus(bundle["model"])
    cam = cam_tool(tensor.clone().requires_grad_(True))
    cam_tool.remove()
    overlay = overlay_heatmap(slice_img, cam)
    gen = _generated_dir()
    Image.fromarray((slice_img * 255).astype(np.uint8)).save(
        os.path.join(gen, f"imaging_{task}_input.png"))
    Image.fromarray(overlay).save(os.path.join(gen, f"imaging_{task}_overlay.png"))
    result["input_image"] = f"generated/imaging_{task}_input.png"
    result["overlay_image"] = f"generated/imaging_{task}_overlay.png"
    return result


def imaging_upload_analysis(task: str, image_bytes: bytes, out_dir: str) -> dict | None:
    """Analyse an image supplied by a signed-in user.

    The image is prepared exactly as the training pipeline prepared its
    inputs (see ``ImagingDataset``): converted to a single grayscale
    channel, resized to the input size recorded in the model artifact,
    and scaled to [0, 1]. No other normalisation is applied. Rendered
    figures are written to ``out_dir`` (the application instance folder,
    outside the tracked project tree) and their file names are returned
    as ``input_file`` and ``overlay_file``.

    Returns None when the task's model artifact is unavailable, and
    raises ValueError with a user-facing message when the file cannot be
    read as a PNG or JPEG image.
    """
    bundle = _load_imaging_model(task)
    if bundle is None:
        return None
    import io
    import uuid

    import torch
    from PIL import Image

    from mednexus.explain.gradcam import GradCAMPlusPlus, overlay_heatmap
    from mednexus.predict import mc_predict

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            if opened.format not in ("PNG", "JPEG"):
                raise ValueError("Please choose a PNG or JPEG image file.")
            gray = opened.convert("L")
    except ValueError:
        raise
    except Exception:
        raise ValueError(
            "The selected file could not be read as an image. "
            "Please choose a PNG or JPEG image and try again.")

    height, width = (int(bundle["input_shape"][0]), int(bundle["input_shape"][1]))
    resampling = getattr(Image, "Resampling", Image)
    gray = gray.resize((width, height), resampling.LANCZOS)
    img = np.asarray(gray).astype(np.float32) / 255.0
    tensor = torch.tensor(img[None, None], dtype=torch.float32)
    result = mc_predict(bundle["model"], (tensor,), n_samples=30,
                        class_names=bundle["classes"])
    result["model_label"] = bundle["label"]
    result["calibrated"] = _calibration_block(task, result,
                                              bundle["classes"])

    cam_tool = GradCAMPlusPlus(bundle["model"])
    cam = cam_tool(tensor.clone().requires_grad_(True))
    cam_tool.remove()
    overlay = overlay_heatmap(img, cam)

    os.makedirs(out_dir, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    input_name = f"upload_{task}_{token}_input.png"
    overlay_name = f"upload_{task}_{token}_overlay.png"
    Image.fromarray((img * 255).astype(np.uint8)).save(
        os.path.join(out_dir, input_name))
    Image.fromarray(overlay).save(os.path.join(out_dir, overlay_name))
    result["input_file"] = input_name
    result["overlay_file"] = overlay_name
    return result
