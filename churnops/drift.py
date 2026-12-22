"""Drift monitoring: Population Stability Index (PSI) and KS statistic.

Reference window = the distribution the model was trained/validated on.
Current window = recent production features. PSI uses decile bins cut on
the reference window; the conventional heuristic thresholds are
PSI < 0.1 stable, 0.1-0.2 watch, > 0.2 alert. Those cutoffs are rules of
thumb, not statistical guarantees (see README failure modes).
"""
from __future__ import annotations

import numpy as np

from .data import FEATURES

PSI_WATCH = 0.1
PSI_ALERT = 0.2
_EPS = 1e-4


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index of current vs reference for one feature."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("reference and current must be non-empty")
    if not (np.all(np.isfinite(reference)) and np.all(np.isfinite(current))):
        raise ValueError("reference and current must be finite")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        # Near-constant reference (e.g. a binary feature with one dominant
        # value): fall back to value-count comparison on the union.
        values = np.unique(np.concatenate([reference, current]))
        ref_pct = np.array([(reference == v).mean() for v in values])
        cur_pct = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts, _ = np.histogram(reference, bins=edges)
        cur_counts, _ = np.histogram(current, bins=edges)
        ref_pct = ref_counts / ref_counts.sum()
        cur_pct = cur_counts / cur_counts.sum()
    ref_pct = np.clip(ref_pct, _EPS, None)
    cur_pct = np.clip(cur_pct, _EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference, current) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max CDF gap), in [0, 1]."""
    reference = np.sort(np.asarray(reference, dtype=float))
    current = np.sort(np.asarray(current, dtype=float))
    if reference.size == 0 or current.size == 0:
        raise ValueError("reference and current must be non-empty")
    grid = np.unique(np.concatenate([reference, current]))
    ref_cdf = np.searchsorted(reference, grid, side="right") / reference.size
    cur_cdf = np.searchsorted(current, grid, side="right") / current.size
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def status_for(psi_value: float) -> str:
    if psi_value > PSI_ALERT:
        return "alert"
    if psi_value > PSI_WATCH:
        return "watch"
    return "stable"


def drift_report(reference_X, current_X, feature_names=FEATURES):
    """Per-feature PSI/KS plus an overall verdict for two feature matrices."""
    reference_X = np.asarray(reference_X, dtype=float)
    current_X = np.asarray(current_X, dtype=float)
    if reference_X.ndim != 2 or current_X.ndim != 2:
        raise ValueError("reference_X and current_X must be 2D matrices")
    if reference_X.shape[1] != len(feature_names) or (
        current_X.shape[1] != len(feature_names)
    ):
        raise ValueError("matrix width must match feature_names")

    per_feature = {}
    for j, name in enumerate(feature_names):
        value = psi(reference_X[:, j], current_X[:, j])
        per_feature[name] = {
            "psi": value,
            "ks": ks_statistic(reference_X[:, j], current_X[:, j]),
            "status": status_for(value),
            "reference_mean": float(reference_X[:, j].mean()),
            "current_mean": float(current_X[:, j].mean()),
        }
    worst = max(per_feature, key=lambda k: per_feature[k]["psi"])
    return {
        "n_reference": int(reference_X.shape[0]),
        "n_current": int(current_X.shape[0]),
        "psi_watch_threshold": PSI_WATCH,
        "psi_alert_threshold": PSI_ALERT,
        "per_feature": per_feature,
        "worst_feature": worst,
        "max_psi": per_feature[worst]["psi"],
        "alert": any(v["status"] == "alert" for v in per_feature.values()),
        "alert_features": [
            k for k, v in per_feature.items() if v["status"] == "alert"
        ],
    }
