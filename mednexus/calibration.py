"""Post-hoc calibration and split-conformal prediction.

Temperature scaling is fitted on validation data and applied to the
predictive probability distribution the platform produces (the Monte
Carlo Dropout mean). Split-conformal prediction sets are built with the
least-ambiguous-classifier score on the calibrated validation
probabilities, at 90% and 95% target coverage.

The functions here operate on plain probability arrays so the same code
serves the offline evaluation (``scripts/evaluate_calibration.py``) and
the web layer, which applies a fitted temperature and conformal cutoff
to a single prediction at a time.
"""
from __future__ import annotations

import numpy as np


def temperature_scale(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to a probability array (rows sum to 1).

    Implemented as softmax(log(p) / T); a positive temperature preserves
    the class ordering of every row, so accuracy is unchanged.
    """
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    scaled = np.log(probs) / float(temperature)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    """Fit the temperature that minimises validation NLL."""
    from scipy.optimize import minimize_scalar

    labels = np.asarray(labels, dtype=np.int64)

    def nll(log_t: float) -> float:
        scaled = temperature_scale(probs, float(np.exp(log_t)))
        p = np.clip(scaled[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.log(p).mean())

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> float:
    """ECE over confidence bins: sum_b (|B_b|/n) * |acc(B_b) - conf(B_b)|."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(labels)) * abs(
            correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def reliability_curve(probs: np.ndarray, labels: np.ndarray,
                      n_bins: int = 15):
    """Per-bin (mean confidence, accuracy, count) for diagram plotting."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    curve = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        curve.append((float(confidences[mask].mean()),
                      float(correct[mask].mean()), int(mask.sum())))
    return curve


def conformal_cutoff(cal_probs: np.ndarray, cal_labels: np.ndarray,
                     coverage: float) -> float:
    """Probability cutoff for split-conformal prediction sets (LAC score).

    Scores are 1 - p(true class) on the calibration split; the cutoff is
    1 - q where q is the ceil((n + 1) * coverage) / n empirical quantile
    of the scores. A test class enters the prediction set when its
    probability is at least the cutoff.
    """
    cal_probs = np.asarray(cal_probs, dtype=np.float64)
    cal_labels = np.asarray(cal_labels, dtype=np.int64)
    scores = 1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    q = float(np.quantile(scores, level, method="higher"))
    return 1.0 - q


def prediction_set(prob_row: np.ndarray, cutoff: float) -> list[int]:
    """Class indices whose probability reaches the conformal cutoff.

    The most probable class is always included, so the set is never
    empty even when the cutoff sits above every probability.
    """
    prob_row = np.asarray(prob_row, dtype=np.float64)
    members = [int(i) for i in np.where(prob_row >= cutoff)[0]]
    top = int(prob_row.argmax())
    if top not in members:
        members.append(top)
    return sorted(members)


def conformal_evaluation(test_probs: np.ndarray, test_labels: np.ndarray,
                         cutoff: float) -> dict:
    """Empirical coverage and mean set size of conformal sets on a split."""
    test_labels = np.asarray(test_labels, dtype=np.int64)
    covered, sizes = 0, []
    for i in range(len(test_labels)):
        members = prediction_set(test_probs[i], cutoff)
        sizes.append(len(members))
        covered += int(test_labels[i] in members)
    return {
        "empirical_coverage": float(covered / max(len(test_labels), 1)),
        "average_set_size": float(np.mean(sizes)) if sizes else 0.0,
    }
