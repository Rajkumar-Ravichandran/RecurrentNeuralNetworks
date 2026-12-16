"""Dependency-light metrics for binary classifier probabilities."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


def binary_classification_metrics(
    labels,
    probabilities,
    *,
    threshold: float = 0.5,
    calibration_bins: int = 10,
) -> dict[str, float | int]:
    """Compute threshold metrics and expected calibration error.

    Probabilities must be finite values in [0, 1]. Calibration bins use
    equal-width intervals, with 1.0 included in the final interval.
    """
    y_true = np.asarray(labels)
    y_prob = np.asarray(probabilities, dtype=float)

    if y_true.ndim != 1 or y_prob.ndim != 1 or y_true.size != y_prob.size or y_true.size == 0:
        raise ValueError("labels and probabilities must be non-empty 1D arrays of equal length")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(y_prob).all() or ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError("probabilities must be finite values between 0 and 1")
    invalid_threshold = (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    )
    if invalid_threshold:
        raise ValueError("threshold must be a finite value between 0 and 1")
    invalid_bin_count = (
        isinstance(calibration_bins, bool)
        or not isinstance(calibration_bins, Integral)
        or calibration_bins < 1
    )
    if invalid_bin_count:
        raise ValueError("calibration_bins must be a positive integer")

    y_true = y_true.astype(np.int8, copy=False)
    y_pred = (y_prob >= threshold).astype(np.int8)
    true_positive = int(np.sum((y_true == 1) & (y_pred == 1)))
    false_positive = int(np.sum((y_true == 0) & (y_pred == 1)))
    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_negative = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = _safe_ratio(true_positive, true_positive + false_positive)
    recall = _safe_ratio(true_positive, true_positive + false_negative)
    specificity = _safe_ratio(true_negative, true_negative + false_positive)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)

    ece = 0.0
    bin_ids = np.minimum((y_prob * calibration_bins).astype(int), calibration_bins - 1)
    for bin_id in range(calibration_bins):
        selected = bin_ids == bin_id
        if selected.any():
            confidence = float(y_prob[selected].mean())
            observed_rate = float(y_true[selected].mean())
            ece += float(selected.mean()) * abs(confidence - observed_rate)

    return {
        "count": int(y_true.size),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": f1,
        "expected_calibration_error": ece,
    }


def _safe_ratio(numerator: float | int, denominator: float | int) -> float:
    return float(numerator / denominator) if denominator else 0.0
