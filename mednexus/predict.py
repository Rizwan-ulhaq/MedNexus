"""Prediction with Monte Carlo Dropout confidence estimates.

Every probabilistic prediction returns the mean class probabilities over
several stochastic forward passes, the predicted class, a confidence
score (mean probability of the predicted class) and an uncertainty score
(predictive entropy). The returned dictionary is the single prediction
format used across the platform.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def enable_dropout_only(model: nn.Module) -> None:
    """Put the model in eval mode but keep dropout layers active."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def mc_predict(model: nn.Module, inputs: tuple[torch.Tensor, ...],
               n_samples: int = 30, class_names: list[str] | None = None) -> dict:
    enable_dropout_only(model)
    device = next(model.parameters()).device
    args = tuple(t.to(device) for t in inputs)
    samples = []
    for _ in range(n_samples):
        logits = model(*args)
        samples.append(torch.softmax(logits, dim=1).cpu().numpy())
    stacked = np.stack(samples)                    # (S, B, C)
    mean_prob = stacked.mean(axis=0)
    std_prob = stacked.std(axis=0)
    entropy = -(mean_prob * np.log(mean_prob + 1e-9)).sum(axis=1)
    results = []
    for i in range(mean_prob.shape[0]):
        pred = int(mean_prob[i].argmax())
        entry = {
            "predicted_index": pred,
            "predicted_class": class_names[pred] if class_names else str(pred),
            "confidence": float(mean_prob[i, pred]),
            "uncertainty_entropy": float(entropy[i]),
            "probabilities": {
                (class_names[c] if class_names else str(c)): float(mean_prob[i, c])
                for c in range(mean_prob.shape[1])
            },
            "probability_std": {
                (class_names[c] if class_names else str(c)): float(std_prob[i, c])
                for c in range(mean_prob.shape[1])
            },
        }
        results.append(entry)
    return results[0] if len(results) == 1 else {"predictions": results}
