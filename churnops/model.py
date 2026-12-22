"""Training, evaluation, persistence, and scoring for the churn model."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, generate, rows_to_matrix

DEFAULT_THRESHOLD = 0.5
MODEL_VERSION = "churnops-0.1.0"


def split(X, y, seed: int = 42, test_size: float = 0.25):
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def make_models(seed: int = 42):
    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            random_state=seed,
        ),
    }


def evaluate(y_true, proba, threshold: float = DEFAULT_THRESHOLD):
    """All headline metrics for one model's predicted probabilities."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if y_true.shape != proba.shape or y_true.size == 0:
        raise ValueError("y_true and proba must be non-empty and same shape")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    pred = (proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    # A constant probability (majority baseline) has no ranking signal;
    # roc_auc_score returns 0.5 for it, which is the honest value.
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
        "predicted_positive_rate": float(pred.mean()),
    }


def train_all(n: int = 6000, seed: int = 42):
    """Train baseline + both models; return (fitted, report).

    fitted maps name -> estimator (baseline is the train prevalence float).
    report carries split sizes, prevalence, and test metrics per model.
    """
    X, y = generate(n=n, seed=seed)
    X_train, X_test, y_train, y_test = split(X, y, seed=seed)
    prevalence = float(y_train.mean())

    fitted = {"majority_baseline": prevalence}
    metrics = {
        "majority_baseline": evaluate(
            y_test, np.full(y_test.shape, prevalence)
        )
    }
    for name, model in make_models(seed=seed).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        metrics[name] = evaluate(y_test, model.predict_proba(X_test)[:, 1])

    report = {
        "n": int(n),
        "seed": int(seed),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_prevalence": prevalence,
        "test_prevalence": float(y_test.mean()),
        "features": list(FEATURES),
        "metrics": metrics,
    }
    return fitted, report


def save_model(model, path, threshold: float = DEFAULT_THRESHOLD,
               metadata: dict | None = None):
    """Pickle the served model. Only load pickles you produced yourself."""
    payload = {
        "model": model,
        "features": list(FEATURES),
        "threshold": float(threshold),
        "version": MODEL_VERSION,
        "metadata": metadata or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(payload, fh)
    return path


def load_model(path):
    with Path(path).open("rb") as fh:
        payload = pickle.load(fh)  # noqa: S301 - own artifact only, see README
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{path} is not a churnops model file")
    if payload.get("features") != FEATURES:
        raise ValueError("model feature list does not match this code version")
    return payload


class Scorer:
    """Thin serving wrapper: validated rows in, probabilities + labels out."""

    def __init__(self, model, threshold: float = DEFAULT_THRESHOLD):
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.model = model
        self.threshold = float(threshold)

    @classmethod
    def from_file(cls, path):
        payload = load_model(path)
        return cls(payload["model"], threshold=payload["threshold"])

    def predict_proba_matrix(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def score_rows(self, rows):
        X = rows_to_matrix(rows)
        proba = self.predict_proba_matrix(X)
        return [
            {
                "churn_probability": float(p),
                "churn_label": int(p >= self.threshold),
                "threshold": self.threshold,
            }
            for p in proba
        ]
