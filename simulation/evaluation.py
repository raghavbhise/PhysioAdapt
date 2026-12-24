"""Simulation component 514: Evaluation metrics against independent ground truth."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Compute MAE and RMSE over finite paired observations."""
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(t) & np.isfinite(p)
    if not np.any(mask):
        return {"mae": float("nan"), "rmse": float("nan"), "n": 0.0}
    diff = p[mask] - t[mask]
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "n": float(np.sum(mask)),
    }


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, and confusion matrix."""
    t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    if t.size == 0 or t.size != p.size:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }
    tp = int(np.sum((t == 1) & (p == 1)))
    fp = int(np.sum((t == 0) & (p == 1)))
    tn = int(np.sum((t == 0) & (p == 0)))
    fn = int(np.sum((t == 1) & (p == 0)))
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def window_error_summary(
    day_indices: Sequence[int],
    abs_errors: Sequence[float],
    window_size: int = 10,
) -> list[dict[str, float]]:
    """Aggregate mean absolute error in consecutive day windows (e.g. 10-day)."""
    buckets: dict[int, list[float]] = {}
    for d, e in zip(day_indices, abs_errors):
        if math.isfinite(e):
            b = int(d // window_size)
            buckets.setdefault(b, []).append(float(e))
    out: list[dict[str, float]] = []
    for b in sorted(buckets.keys()):
        vals = buckets[b]
        out.append(
            {
                "window_index": float(b),
                "start_day": float(b * window_size + 1),
                "end_day": float((b + 1) * window_size),
                "mae": float(np.mean(vals)),
                "count": float(len(vals)),
            }
        )
    return out
