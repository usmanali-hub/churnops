"""churnops: churn model with drift monitoring (synthetic data)."""
from .data import FEATURES, generate
from .drift import drift_report, ks_statistic, psi
from .model import Scorer, evaluate, train_all

__all__ = [
    "FEATURES", "generate", "drift_report", "ks_statistic", "psi",
    "Scorer", "evaluate", "train_all",
]
__version__ = "0.1.0"
