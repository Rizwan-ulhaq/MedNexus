"""External validation and domain-shift robustness evaluation.

External validation evaluates the installed artifacts on independently
compiled public collections that were not used in training, one per
modality where a defensible class mapping exists. Where no defensible
independent collection could be obtained, the outcome is recorded as
not available, with the reason, rather than forcing a mapping.

The domain-shift study applies controlled intensity and resolution
shifts to the internal held-out test splits and measures accuracy
before and after two mitigations: per-image intensity normalisation
matched to the training distribution, and test-time augmentation
(probability averaging over a horizontal flip).

Outputs: ``results/external_validation.json``. The JSON records
collections generically; provenance detail belongs in the private
methodology note, not in the project tree.
"""
from __future__ import annotations

import hashlib
import io
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from .config import artifacts_dir, default_data_dir, results_dir, set_seed
from .data.imaging_data import load_imaging_split, task_classes
from .evaluate_calibration import load_imaging_artifact

IMAGING_LIMITS = {"xray": None, "ct": 2000, "mri": None, "mra": None}


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------

def probs_from_float(model, arr: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Deterministic softmax probabilities for float images in [0, 1]
    shaped (N, H, W) or (N, D, H, W); a channel axis is added."""
    collected = []
    with torch.no_grad():
        for i in range(0, len(arr), batch_size):
            chunk = np.ascontiguousarray(arr[i:i + batch_size][:, None])
            logits = model(torch.tensor(chunk, dtype=torch.float32))
            collected.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(collected)


def accuracy_f1(labels: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro",
                                   zero_division=0)),
        "n": int(len(labels)),
    }


def _download(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    import requests

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return dest


def _ahash(img: np.ndarray) -> int:
    """64-bit average hash of a 2D grayscale array."""
    small = np.asarray(
        _resize_uint8(img, (8, 8)), dtype=np.float64)
    bits = (small > small.mean()).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def _resize_uint8(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    resampling = getattr(Image, "Resampling", Image)
    out = Image.fromarray(img.astype(np.uint8)).resize(
        (size[1], size[0]), resampling.LANCZOS)
    return np.asarray(out)


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ----------------------------------------------------------------------
# External collections
# ----------------------------------------------------------------------

def load_external_mri(cache_dir: str, data_dir: str):
    """An independently compiled four-category brain MRI collection.

    Returns (images, labels, public_info, private_info). Raises
    RuntimeError with the reason when the collection cannot be used.
    """
    import pyarrow.parquet as pq

    url = os.environ.get("MEDNEXUS_EXT_MRI_URL")
    if not url:
        raise RuntimeError("external MRI location not configured")
    path = _download(url, os.path.join(cache_dir, "external_mri.parquet"))
    table = pq.read_table(path)
    names = table.column_names
    image_col = next((c for c in names if "image" in c.lower()), None)
    label_col = next((c for c in names if "label" in c.lower()), None)
    if image_col is None or label_col is None:
        raise RuntimeError(f"unexpected schema: {names}")
    # Class names from the parquet schema metadata when present.
    label_names = None
    meta = table.schema.metadata or {}
    if b"huggingface" in meta:
        features = json.loads(meta[b"huggingface"])["info"]["features"]
        if features.get(label_col, {}).get("_type") == "ClassLabel":
            label_names = features[label_col]["names"]
    labels_raw = table.column(label_col).to_pylist()
    if label_names is None:
        if isinstance(labels_raw[0], str):
            label_names = sorted(set(labels_raw))
        else:
            raise RuntimeError("label names not recoverable from schema")
    def map_name(key: str):
        # Source collections name their folders e.g. "glioma_tumor",
        # which normalises to "gliomatumor"; match on the tumour type
        # prefix and on the known no-tumour spellings.
        if key.startswith("glioma"):
            return "Glioma"
        if key.startswith("meningioma"):
            return "Meningioma"
        if key.startswith("pituitary"):
            return "Pituitary Tumour"
        if key in ("notumor", "notumour", "normal", "healthy", "none"):
            return "No Tumour"
        return None
    classes = task_classes(data_dir, "mri")
    class_index = {name: i for i, name in enumerate(classes)}
    images_col = table.column(image_col).to_pylist()

    def to_array(item) -> np.ndarray:
        raw = item["bytes"] if isinstance(item, dict) else item
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as opened:
            gray = opened.convert("L")
        return _resize_uint8(np.asarray(gray), (64, 64))

    # Hashes of the internal test split for duplicate removal.
    test_images, _ = load_imaging_split(data_dir, "mri", "test")
    exact = {hashlib.md5(img.tobytes()).hexdigest() for img in test_images}
    hashes = [_ahash(img) for img in test_images]

    rng = np.random.RandomState(42)
    per_class: dict[int, list[np.ndarray]] = {i: [] for i in range(len(classes))}
    dropped_exact = dropped_near = skipped_unmapped = 0
    order = rng.permutation(len(labels_raw))
    for idx in order:
        raw_label = labels_raw[idx]
        name = (label_names[raw_label] if isinstance(raw_label, int)
                else raw_label)
        key = str(name).lower().replace(" ", "").replace("_", "")
        mapped = map_name(key)
        if mapped is None or mapped not in class_index:
            skipped_unmapped += 1
            continue
        target = class_index[mapped]
        if len(per_class[target]) >= 200:
            continue
        arr = to_array(images_col[idx])
        if hashlib.md5(arr.tobytes()).hexdigest() in exact:
            dropped_exact += 1
            continue
        h = _ahash(arr)
        if any(_hamming(h, other) <= 2 for other in hashes):
            dropped_near += 1
            continue
        per_class[target].append(arr)
    images, labels = [], []
    for cls_idx in sorted(per_class):
        images.extend(per_class[cls_idx])
        labels.extend([cls_idx] * len(per_class[cls_idx]))
    if not images:
        raise RuntimeError("no usable images after mapping and dedupe")
    public = {
        "description": "An independently compiled public collection of"
                       " brain tumour MRI scans in the same four"
                       " categories, obtained separately from the"
                       " training data. Exact and near-duplicate images"
                       " matching the internal test split were removed"
                       " before evaluation; residual overlap from shared"
                       " upstream sources cannot be fully excluded.",
        "n_exact_duplicates_removed": int(dropped_exact),
        "n_near_duplicates_removed": int(dropped_near),
        "per_class_counts": {classes[k]: len(v)
                             for k, v in per_class.items()},
    }
    private = {"source": "configured external MRI collection",
               "skipped_unmapped": int(skipped_unmapped),
               "per_class": {classes[k]: len(v)
                             for k, v in per_class.items()}}
    return (np.stack(images), np.array(labels, dtype=np.int64),
            public, private)


def load_external_xray(cache_dir: str, data_dir: str):
    """An independent chest radiograph collection (different hospital
    system from the training data), restricted to records labelled
    exactly 'No Finding' or exactly 'Pneumonia'."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    template = os.environ.get("MEDNEXUS_EXT_XRAY_URL_TEMPLATE")
    if not template:
        raise RuntimeError("external X-ray location not configured")
    tables = []
    for shard in ("test-00000-of-00002", "test-00001-of-00002"):
        url = template.format(shard=shard)
        path = _download(url, os.path.join(
            cache_dir, f"external_xray_{shard}.parquet"))
        tables.append(pq.read_table(path))
    table = pa.concat_tables(tables)
    names = table.column_names
    image_col = next((c for c in names if "image" in c.lower()), None)
    label_col = next((c for c in names
                      if c.lower() in ("labels", "label", "findings",
                                       "finding_labels")), None)
    if image_col is None or label_col is None:
        raise RuntimeError(f"unexpected schema: {names}")
    # The label column holds lists of integer codes; the code-to-name
    # mapping is recorded in the schema metadata.
    label_names = None
    meta = table.schema.metadata or {}
    if b"huggingface" in meta:
        features = json.loads(meta[b"huggingface"])["info"]["features"]
        spec = features.get(label_col, {})
        inner = spec.get("feature", spec)
        if inner.get("_type") == "ClassLabel":
            label_names = inner["names"]
    labels_raw = table.column(label_col).to_pylist()
    images_col = table.column(image_col).to_pylist()

    def label_set(value):
        if isinstance(value, (list, tuple)):
            out = set()
            for v in value:
                if isinstance(v, int) and label_names is not None:
                    out.add(label_names[v])
                else:
                    out.add(str(v).strip())
            return out
        return {part.strip() for part in str(value).split("|")}

    classes = task_classes(data_dir, "xray")  # ['normal', 'pneumonia']
    # Multi-label source: a record counts as normal only when its sole
    # label is 'No Finding' (exclusive by construction in this
    # collection), and as pneumonia whenever the pneumonia label is
    # present, alone or alongside other findings.
    per_class: dict[int, list[int]] = {0: [], 1: []}
    for idx in range(len(labels_raw)):
        found = label_set(labels_raw[idx])
        if found == {"No Finding"}:
            per_class[0].append(int(idx))
        elif "Pneumonia" in found:
            per_class[1].append(int(idx))
    if not per_class[0] or not per_class[1]:
        raise RuntimeError(
            f"insufficient mapped records: "
            f"{ {classes[k]: len(v) for k, v in per_class.items()} }")
    images, labels = [], []
    for cls_idx in (0, 1):
        for idx in per_class[cls_idx]:
            item = images_col[idx]
            raw = item["bytes"] if isinstance(item, dict) else item
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as opened:
                gray = opened.convert("L")
            images.append(_resize_uint8(np.asarray(gray), (28, 28)))
            labels.append(cls_idx)
    public = {
        "description": "Chest radiographs from a different hospital"
                       " system than the training data. Records whose"
                       " only label is 'No Finding' map to normal;"
                       " records carrying the pneumonia label, alone or"
                       " with other findings, map to pneumonia. Pneumonia"
                       " records are uncommon in this collection, so the"
                       " pneumonia side of the estimate rests on few"
                       " films and should be read with that caution.",
        "per_class_counts": {classes[k]: len(v)
                             for k, v in per_class.items()},
    }
    private = {"source": "configured external chest X-ray collection",
               "per_class": {classes[k]: len(v)
                             for k, v in per_class.items()}}
    return (np.stack(images), np.array(labels, dtype=np.int64),
            public, private)


def load_external_ecg(data_dir: str):
    """A second, independent ECG database read through wfdb.

    Only records whose recorded diagnosis maps defensibly onto the
    platform's categories are used: healthy control -> Normal,
    myocardial infarction -> Myocardial Infarction, bundle branch block
    -> Conduction Disturbance, hypertrophy -> Hypertrophy. The ST/T
    Change category has no counterpart in this collection and is
    reported as absent. Returns (probs, labels, classes_present,
    public_info, private_info); probabilities come from the installed
    fusion artifact.
    """
    import requests
    import wfdb

    from .data.ecg_data import (class_names, load_metadata,
                                signal_features, tabular_features)
    from .models.fusion import FusionClassifier

    base = os.environ.get("MEDNEXUS_EXT_ECG_BASE_URL")
    pn_dir = os.environ.get("MEDNEXUS_EXT_ECG_PN_DIR")
    if not base or not pn_dir:
        raise RuntimeError("external ECG location not configured")
    listing = requests.get(base + "RECORDS", timeout=60)
    listing.raise_for_status()
    records = [line.strip() for line in listing.text.splitlines()
               if line.strip()]

    # Probe one signal file: full-length recordings are downloaded whole
    # by the available tooling, so confirm the sizes are workable first.
    probe = requests.head(base + records[0] + ".dat", timeout=60,
                          allow_redirects=True)
    size_mb = int(probe.headers.get("Content-Length", 0)) / 1e6
    if size_mb > 15:
        raise RuntimeError(
            f"signal files average several MB and the first probed file"
            f" is {size_mb:.1f} MB; selective segment download is not"
            " supported by the available tooling")

    diagnosis_map = [
        ("healthy control", "Normal"),
        ("myocardial infarction", "Myocardial Infarction"),
        ("bundle branch block", "Conduction Disturbance"),
        ("hypertrophy", "Hypertrophy"),
    ]
    classes = class_names(load_metadata(data_dir))
    class_index = {name: i for i, name in enumerate(classes)}

    ckpt = torch.load(os.path.join(artifacts_dir(), "ecg_fusion.pt"),
                      map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = FusionClassifier(
        26, len(classes), embed_dim=cfg["embed_dim"], dropout=cfg["dropout"],
        n_leads=cfg["n_leads"], conv_channels=cfg["conv_channels"],
        hidden_size=cfg["hidden_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = np.load(os.path.join(artifacts_dir(), "ecg_tabular_scaler.npz"))
    mu, sd = scaler["mean"], scaler["std"]

    signals, tabulars, labels, used = [], [], [], []
    skipped = 0
    for name in records:
        try:
            header = wfdb.rdheader(name, pn_dir=pn_dir)
        except Exception:
            skipped += 1
            continue
        comments = " ".join(header.comments or []).lower()
        mapped = next((target for key, target in diagnosis_map
                       if key in comments), None)
        if mapped is None:
            skipped += 1
            continue
        age, sex = None, 0.0
        for comment in header.comments or []:
            text = comment.lower()
            if "age" in text:
                digits = "".join(ch for ch in text if ch.isdigit())
                if digits:
                    age = float(digits)
            if "sex: m" in text or "sex m" in text:
                sex = 0.0
            if "sex: f" in text or "sex f" in text:
                sex = 1.0
        try:
            record = wfdb.rdrecord(name, pn_dir=pn_dir, sampfrom=0,
                                   sampto=10000)
        except Exception:
            skipped += 1
            continue
        sig = np.asarray(record.p_signal, dtype=np.float32).T  # (leads, N)
        if sig.shape[0] < 12 or sig.shape[1] < 10000:
            skipped += 1
            continue
        raw = sig[:12, :10000].reshape(12, 500, 20).mean(axis=2)
        tabulars.append(tabular_features(age, sex, raw))
        mean = raw.mean(axis=1, keepdims=True)
        std = raw.std(axis=1, keepdims=True) + 1e-6
        signals.append(((raw - mean) / std).astype(np.float32))
        labels.append(class_index[mapped])
        used.append(name)
    if not labels:
        raise RuntimeError("no records could be mapped and read")
    signals_arr = np.stack(signals)
    tabular_arr = ((np.stack(tabulars) - mu) / sd).astype(np.float32)
    collected = []
    with torch.no_grad():
        for i in range(0, len(labels), 64):
            logits = model(
                torch.tensor(signals_arr[i:i + 64], dtype=torch.float32),
                torch.tensor(tabular_arr[i:i + 64], dtype=torch.float32))
            collected.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(collected)
    present = sorted({classes[int(y)] for y in labels})
    public = {
        "description": "Records from a second, independent ECG database"
                       " read through the waveform tooling. Only records"
                       " whose recorded diagnosis maps directly onto a"
                       " platform category were evaluated (healthy"
                       " control, myocardial infarction, bundle branch"
                       " block, hypertrophy). The ST/T Change category"
                       " has no counterpart in this collection.",
        "classes_present": present,
    }
    private = {"source": "configured external ECG collection",
               "records_used": len(used), "records_skipped": int(skipped),
               "probe_file_mb": round(size_mb, 2)}
    return probs, np.array(labels, dtype=np.int64), public, private


def ct_external_verdict() -> dict:
    """The CT task's eleven categories come from one specific slice
    collection; the other public organ-slice classification sets are
    derived from that same collection in different views, so no
    independent label-compatible collection exists to validate
    against."""
    return {
        "status": "not available",
        "reason": "No independent public collection with a defensible"
                  " mapping to the eleven organ categories was found."
                  " The other public organ-slice classification sets"
                  " are derived from the same source collection as the"
                  " training data (in different anatomical views), so"
                  " evaluating on them would not be an independent"
                  " validation.",
    }


# ----------------------------------------------------------------------
# Domain-shift study
# ----------------------------------------------------------------------

def _shift(arr: np.ndarray, kind: str, rng: np.random.RandomState) -> np.ndarray:
    from scipy import ndimage

    if kind == "intensity_scale_down":
        return arr * 0.7
    if kind == "intensity_scale_up":
        return np.clip(arr * 1.3, 0.0, 1.0)
    if kind == "gaussian_noise_moderate":
        return np.clip(arr + rng.normal(0, 0.05, arr.shape), 0.0, 1.0)
    if kind == "gaussian_noise_strong":
        return np.clip(arr + rng.normal(0, 0.10, arr.shape), 0.0, 1.0)
    if kind == "downscale_upscale":
        out = np.empty_like(arr)
        for i in range(len(arr)):
            small = ndimage.zoom(arr[i], 0.5, order=1)
            back = ndimage.zoom(small, 2.0, order=1)
            # Zoom round-trips can drift by a voxel on odd shapes; crop
            # or pad back to the original shape.
            slices = tuple(slice(0, s) for s in arr[i].shape)
            canvas = np.zeros_like(arr[i])
            canvas[slices] = back[slices]
            out[i] = canvas
        return out
    raise ValueError(kind)


SHIFTS = ("intensity_scale_down", "intensity_scale_up",
          "gaussian_noise_moderate", "gaussian_noise_strong",
          "downscale_upscale")


def _intensity_normalise(arr: np.ndarray, train_mean: float,
                         train_std: float) -> np.ndarray:
    flat = arr.reshape(len(arr), -1)
    means = flat.mean(axis=1)
    stds = flat.std(axis=1) + 1e-6
    normed = (arr - means.reshape((-1,) + (1,) * (arr.ndim - 1))) \
        / stds.reshape((-1,) + (1,) * (arr.ndim - 1))
    return np.clip(normed * train_std + train_mean, 0.0, 1.0)


def domain_shift_study(data_dir: str) -> dict:
    study: dict = {}
    for task in ("xray", "ct", "mri", "mra"):
        model, _ckpt = load_imaging_artifact(task)
        limit = IMAGING_LIMITS[task]
        test_images, test_labels = load_imaging_split(
            data_dir, task, "test", limit=limit, seed=42)
        train_images, _ = load_imaging_split(data_dir, task, "train",
                                             limit=2000, seed=42)
        test = test_images.astype(np.float32) / 255.0
        train_float = train_images.astype(np.float32) / 255.0
        train_mean = float(train_float.mean())
        train_std = float(train_float.std())
        batch = 16 if task == "mra" else 64
        clean = probs_from_float(model, test, batch)
        entry = {"n_test": int(len(test_labels)),
                 "clean": accuracy_f1(test_labels, clean),
                 "shifts": {}}
        for kind in SHIFTS:
            rng = np.random.RandomState(42)
            shifted = _shift(test, kind, rng).astype(np.float32)
            base = probs_from_float(model, shifted, batch)
            normed = _intensity_normalise(shifted, train_mean, train_std)
            norm_probs = probs_from_float(model, normed, batch)
            flipped = probs_from_float(
                model, np.ascontiguousarray(shifted[:, ..., ::-1]), batch)
            tta = 0.5 * (base + flipped)
            entry["shifts"][kind] = {
                "shifted": accuracy_f1(test_labels, base),
                "with_intensity_normalisation": accuracy_f1(
                    test_labels, norm_probs),
                "with_test_time_augmentation": accuracy_f1(
                    test_labels, tta),
            }
            print(f"[shift] {task} {kind}:", json.dumps(entry["shifts"][kind]),
                  flush=True)
        study[task] = entry
        print(f"[shift] {task} clean:", json.dumps(entry["clean"]), flush=True)
    return study


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main(data_dir: str | None = None) -> dict:
    set_seed(42)
    data_dir = data_dir or default_data_dir()
    cache_dir = os.path.join(data_dir, "external_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(results_dir(), exist_ok=True)
    out: dict = {"external": {}, "domain_shift": {}}
    internal = {}
    try:
        with open(os.path.join(results_dir(), "imaging_metrics.json")) as f:
            internal = json.load(f)
    except Exception:
        internal = {}
    ecg_internal = {}
    try:
        with open(os.path.join(results_dir(), "ecg_metrics.json")) as f:
            ecg_internal = json.load(f).get("cross_attention_fusion", {})
    except Exception:
        ecg_internal = {}

    def record_external(modality, probs, labels, public, private):
        metrics = accuracy_f1(labels, probs)
        entry = {"status": "evaluated", **public, **metrics}
        reference = None
        if modality == "ecg":
            reference = ecg_internal
        elif modality in internal:
            # The internal reference is the deployed model's own test
            # entry, identified by the architecture recorded in its
            # checkpoint (the hybrid unless an ``arch`` field says
            # otherwise).
            key = "hybrid_cnn_transformer"
            try:
                ckpt = torch.load(os.path.join(
                    artifacts_dir(), f"imaging_{modality}_hybrid.pt"),
                    map_location="cpu", weights_only=False)
                if ckpt.get("arch") == "resnet18":
                    key = "resnet18"
            except Exception:
                pass
            reference = internal[modality].get(key, {})
        if reference and reference.get("accuracy") is not None:
            entry["internal_test_accuracy"] = reference["accuracy"]
            entry["internal_test_macro_f1"] = reference.get("macro_f1")
            entry["accuracy_change"] = round(
                metrics["accuracy"] - reference["accuracy"], 4)
        out["external"][modality] = entry
        print(f"[external] {modality}:", json.dumps(entry), flush=True)
        print(f"[external] {modality} provenance:", json.dumps(private),
              flush=True)

    try:
        images, labels, public, private = load_external_xray(cache_dir,
                                                             data_dir)
        model, _ = load_imaging_artifact("xray")
        probs = probs_from_float(model, images.astype(np.float32) / 255.0)
        record_external("xray", probs, labels, public, private)
    except Exception as exc:
        out["external"]["xray"] = {
            "status": "not available",
            "reason": f"{type(exc).__name__}: {exc}"}
        print("[external] xray failed:", exc, flush=True)

    try:
        images, labels, public, private = load_external_mri(cache_dir,
                                                            data_dir)
        model, _ = load_imaging_artifact("mri")
        probs = probs_from_float(model, images.astype(np.float32) / 255.0)
        record_external("mri", probs, labels, public, private)
    except Exception as exc:
        out["external"]["mri"] = {
            "status": "not available",
            "reason": f"{type(exc).__name__}: {exc}"}
        print("[external] mri failed:", exc, flush=True)

    out["external"]["ct"] = ct_external_verdict()
    print("[external] ct:", json.dumps(out["external"]["ct"]), flush=True)

    try:
        probs, labels, public, private = load_external_ecg(data_dir)
        record_external("ecg", probs, labels, public, private)
    except Exception as exc:
        out["external"]["ecg"] = {
            "status": "not available",
            "reason": f"{type(exc).__name__}: {exc}"}
        print("[external] ecg failed:", exc, flush=True)

    out["domain_shift"] = domain_shift_study(data_dir)

    with open(os.path.join(results_dir(), "external_validation.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
