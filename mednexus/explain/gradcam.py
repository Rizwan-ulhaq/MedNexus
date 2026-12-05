"""Grad-CAM++ heatmaps for the imaging models.

Implements the Grad-CAM++ weighting (second- and third-order gradient
terms) over the final convolutional feature map retained by the imaging
networks, and renders an overlay for planar images. For volumetric
inputs the central slice is visualised.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class GradCAMPlusPlus:
    def __init__(self, model: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hooks = []
        self._register()

    def _register(self) -> None:
        # Hook the module whose output the imaging networks retain as
        # ``last_feature_map``: the hybrid network's stem output, or the
        # convolutional baseline's feature stack. Fall back to the last
        # convolution found in the model.
        target = None
        for path in (("stem", "block2"), ("features",)):
            module = self.model
            try:
                for attr in path:
                    module = getattr(module, attr)
                target = module
                break
            except AttributeError:
                continue
        if target is None:
            for module in self.model.modules():
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target = module
        if target is None:
            raise ValueError("no convolutional layer found for Grad-CAM++")

        def fwd_hook(_, __, output):
            self._activations = output

        def bwd_hook(_, __, grad_output):
            self._gradients = grad_output[0]

        self._hooks.append(target.register_forward_hook(fwd_hook))
        self._hooks.append(target.register_full_backward_hook(bwd_hook))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]
        score.backward()
        acts = self._activations[0]          # (C, *spatial)
        grads = self._gradients[0]           # (C, *spatial)
        # Grad-CAM++ pixel-wise weights.
        grads2 = grads ** 2
        grads3 = grads2 * grads
        spatial_axes = tuple(range(1, acts.dim()))
        denom = 2 * grads2 + (acts * grads3).sum(dim=spatial_axes, keepdim=True)
        alpha = torch.where(denom != 0, grads2 / (denom + 1e-8), torch.zeros_like(grads))
        weights = (alpha * torch.relu(grads)).sum(dim=spatial_axes)   # (C,)
        cam = torch.relu((weights.view(-1, *([1] * len(spatial_axes))) * acts).sum(dim=0))
        cam = cam.detach().cpu().numpy()
        if cam.ndim == 3:  # volume -> central slice
            cam = cam[cam.shape[0] // 2]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def overlay_heatmap(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Blend a grayscale image (H, W in [0, 1]) with a heatmap; returns
    an (H, W, 3) uint8 RGB array."""
    import matplotlib
    import torch.nn.functional as F

    cam_t = torch.tensor(cam, dtype=torch.float32)[None, None]
    cam_up = F.interpolate(cam_t, size=image.shape, mode="bilinear",
                           align_corners=False)[0, 0].numpy()
    heat = matplotlib.colormaps["jet"](cam_up)[:, :, :3]
    base = np.stack([image] * 3, axis=-1)
    blended = 0.55 * base + 0.45 * heat
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
