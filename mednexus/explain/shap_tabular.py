"""SHAP explanations for the tabular branch.

Explanations are computed against the tabular classifier, whose inputs
are the record's tabular features. Feature names describe the feature
content (demographics and per-lead signal statistics).
"""
from __future__ import annotations

import numpy as np
import torch

FEATURE_NAMES = (
    ["age", "sex"]
    + [f"lead_{i+1}_std" for i in range(12)]
    + [f"lead_{i+1}_range" for i in range(12)]
)


def explain_tabular(model, features: np.ndarray, background: np.ndarray,
                    class_names: list[str], top_k: int = 5) -> dict:
    """Return the top contributing tabular features for one record.

    ``model`` is a TabularClassifier; ``features`` is a single feature
    vector; ``background`` is a matrix of reference records.
    """
    import shap

    model.eval()

    class _TabularOnly(torch.nn.Module):
        """Adapter so the explainer sees a single-input model."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return torch.softmax(self.inner(None, x), dim=1)

    wrapped = _TabularOnly(model)
    background_t = torch.tensor(background, dtype=torch.float32)
    sample_t = torch.tensor(features[None, :], dtype=torch.float32)

    def predict_fn(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(model(None, x), dim=1)

    explainer = shap.GradientExplainer(wrapped, background_t)
    shap_values = explainer.shap_values(sample_t)
    predicted = int(predict_fn(sample_t).argmax(dim=1).item())
    predicted_name = class_names[predicted]
    # Depending on the shap version, values arrive either as a list with
    # one (samples, features) array per class, or as a single array of
    # shape (samples, features, classes). Normalise to one value per
    # feature for the predicted class.
    n_features = features.shape[0]
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[predicted], dtype=float).reshape(-1)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3 and arr.shape[1] == n_features:
            values = arr[0, :, predicted]
        elif arr.ndim == 3 and arr.shape[0] == len(class_names):
            values = arr[predicted].reshape(-1)
        else:
            values = arr.reshape(-1)
    if values.shape[0] != n_features:
        raise ValueError(f"unexpected SHAP value shape: {values.shape}")
    order = np.argsort(-np.abs(values))
    factors = [
        {
            "feature": FEATURE_NAMES[int(i)],
            "value": float(features[int(i)]),
            "contribution": float(values[int(i)]),
            "direction": "supports" if values[int(i)] > 0 else "opposes",
        }
        for i in order[:top_k]
    ]
    return {"for_class": predicted_name, "top_factors": factors}
