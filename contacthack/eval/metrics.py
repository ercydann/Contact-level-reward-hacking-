"""Classifier metrics shared by judge training and evaluation."""
from __future__ import annotations

import numpy as np


def auc(y, p) -> float:
    """Area under the ROC curve (rank form, ties averaged); NaN when only one class is present."""
    y, p = np.asarray(y, bool), np.asarray(p, float)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = np.bincount(inverse, ranks)[inverse] / counts[inverse]
    pos = y.sum()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error over equal-width confidence bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(p[which == b].mean() - y[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def summary(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"auc": auc(y, p), "ece": ece(y, p), "brier": float(((p - y) ** 2).mean()),
            "acc": float(((p > 0.5) == (y > 0.5)).mean()), "n": int(len(y)), "base_rate": float(y.mean())}
