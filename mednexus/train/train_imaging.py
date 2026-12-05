"""Train and evaluate the imaging branch.

For each imaging task (planar X-ray, planar CT, volumetric MRI-family)
the hybrid CNN-Transformer encoder is trained alongside a convolutional
baseline on identical splits, evaluated on the held-out test split, and
a Grad-CAM++ explanation figure is rendered from a real test image.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import ImagingConfig, artifacts_dir, default_data_dir, results_dir, set_seed
from ..data.imaging_data import ImagingDataset, load_imaging_split, task_classes
from ..explain.gradcam import GradCAMPlusPlus, overlay_heatmap
from ..models.imaging import CompactCNN, HybridImagingNet, resnet_baseline
from .common import classification_metrics, predict_probs, train_classifier

TASKS = {
    # task folder -> (train limit, val limit, test limit)
    "xray": (None, None, None),
    "ct": (6000, 1000, 2000),
    "mri": (None, None, None),
    "mra": (None, None, None),
}


def build_models(task_images: np.ndarray, n_classes: int, cfg: ImagingConfig):
    is_volume = task_images.ndim == 4
    spatial_dims = 3 if is_volume else 2
    input_shape = tuple(task_images.shape[1:])
    hybrid = HybridImagingNet(spatial_dims, input_shape, n_classes,
                              embed_dim=cfg.embed_dim, depth=cfg.depth,
                              num_heads=cfg.num_heads, dropout=cfg.dropout)
    if is_volume:
        baseline = CompactCNN(3, n_classes, dropout=cfg.dropout)
        baseline_name = "compact_cnn"
    else:
        baseline = resnet_baseline(n_classes)
        baseline_name = "resnet18"
    return hybrid, baseline, baseline_name, spatial_dims, input_shape


def gradcam_figure(model, images: np.ndarray, labels: np.ndarray,
                   probs: np.ndarray, path: str) -> None:
    """Render input / heatmap / overlay panels for one test example."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    correct = np.where(probs.argmax(axis=1) == labels)[0]
    idx = int(correct[0]) if len(correct) else 0
    img = images[idx].astype(np.float32) / 255.0
    volume = img.ndim == 3
    slice_img = img[img.shape[0] // 2] if volume else img
    x = torch.tensor(img[None, None], dtype=torch.float32)
    if volume:
        x = x  # (1, 1, D, H, W)
    cam_tool = GradCAMPlusPlus(model)
    cam = cam_tool(x)
    cam_tool.remove()
    overlay = overlay_heatmap(slice_img, cam)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(slice_img, cmap="gray")
    axes[0].set_title("Input")
    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM++")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train_task(task: str, data_dir: str, cfg: ImagingConfig, device: str = "cpu") -> dict:
    classes = task_classes(data_dir, task)
    n_classes = len(classes)
    train_lim, val_lim, test_lim = TASKS[task]
    tr_img, tr_lab = load_imaging_split(data_dir, task, "train", train_lim, cfg.seed)
    va_img, va_lab = load_imaging_split(data_dir, task, "val", val_lim, cfg.seed)
    te_img, te_lab = load_imaging_split(data_dir, task, "test", test_lim, cfg.seed)
    print(f"[{task}] classes={n_classes} train={len(tr_lab)} val={len(va_lab)} test={len(te_lab)}",
          flush=True)

    def loader(images, labels, shuffle=False):
        return DataLoader(ImagingDataset(images, labels), batch_size=cfg.batch_size,
                          shuffle=shuffle)

    hybrid, baseline, baseline_name, spatial_dims, input_shape = build_models(tr_img, n_classes, cfg)
    out: dict = {"classes": classes, "spatial_dims": spatial_dims,
                 "split_sizes": {"train": int(len(tr_lab)), "val": int(len(va_lab)),
                                 "test": int(len(te_lab))}}

    train_classifier(hybrid, loader(tr_img, tr_lab, True), loader(va_img, va_lab),
                     cfg.epochs, cfg.lr, cfg.weight_decay, device, False, f"{task}-hybrid")
    probs, y = predict_probs(hybrid, loader(te_img, te_lab), device, False)
    out["hybrid_cnn_transformer"] = classification_metrics(y, probs)

    train_classifier(baseline, loader(tr_img, tr_lab, True), loader(va_img, va_lab),
                     cfg.epochs, cfg.lr, cfg.weight_decay, device, False, f"{task}-{baseline_name}")
    probs_b, _ = predict_probs(baseline, loader(te_img, te_lab), device, False)
    out[baseline_name] = classification_metrics(y, probs_b)

    torch.save({"state_dict": hybrid.state_dict(), "classes": classes,
                "spatial_dims": spatial_dims, "input_shape": list(input_shape),
                "config": cfg.__dict__},
               os.path.join(artifacts_dir(), f"imaging_{task}_hybrid.pt"))
    gradcam_figure(hybrid, te_img, te_lab, probs,
                   os.path.join(results_dir(), f"imaging_{task}_gradcam.png"))
    return out


def main(data_dir: str | None = None) -> dict:
    cfg = ImagingConfig()
    set_seed(cfg.seed)
    data_dir = data_dir or default_data_dir()
    os.makedirs(results_dir(), exist_ok=True)
    os.makedirs(artifacts_dir(), exist_ok=True)
    cfg.save(os.path.join(results_dir(), "imaging_config.json"))
    results: dict = {}
    for task in TASKS:
        folder = os.path.join(data_dir, "imaging", task)
        if not os.path.isdir(folder):
            results[task] = {"status": "data not available"}
            continue
        t0 = time.time()
        try:
            results[task] = train_task(task, data_dir, cfg)
        except Exception as exc:  # record and continue with other tasks
            results[task] = {"status": f"failed: {type(exc).__name__}: {exc}"}
        results[task]["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(results_dir(), "imaging_metrics.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"[{task}] done:", results[task], flush=True)
    return results


if __name__ == "__main__":
    main()
