"""Seeded synthetic customer data with known churn drivers.

No real customer data is used anywhere in this repo. The generator draws
features from simple distributions and labels churn from a logistic model
whose coefficients are stated below, so the "true" drivers are known and a
fitted model can be sanity-checked against them.
"""
from __future__ import annotations

import numpy as np

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "usage_gb_30d",
    "login_days_30d",
    "month_to_month",
    "payment_failures_12m",
    "discount_pct",
]

# True log-odds contributions used to label the synthetic data.
TRUE_INTERCEPT = 0.35
TRUE_COEF = {
    "tenure_months": -0.035,
    "monthly_charges": 0.018,
    "support_tickets_90d": 0.55,
    "usage_gb_30d": -0.012,
    "login_days_30d": -0.07,
    "month_to_month": 0.95,
    "payment_failures_12m": 0.60,
    "discount_pct": -0.025,
}

# Plausible ranges, also used to validate scoring input.
FEATURE_RANGES = {
    "tenure_months": (0.0, 120.0),
    "monthly_charges": (0.0, 500.0),
    "support_tickets_90d": (0.0, 50.0),
    "usage_gb_30d": (0.0, 1000.0),
    "login_days_30d": (0.0, 30.0),
    "month_to_month": (0.0, 1.0),
    "payment_failures_12m": (0.0, 24.0),
    "discount_pct": (0.0, 90.0),
}


def generate(n: int = 6000, seed: int = 42, shifted: bool = False):
    """Return (X, y) with X shape (n, len(FEATURES)) and y in {0, 1}.

    shifted=True simulates a drifted production window: prices up, more
    support tickets and payment failures, shorter tenure, more
    month-to-month contracts, lower engagement. The labelling rule is
    unchanged; only the feature distribution moves.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)

    if shifted:
        tenure = rng.gamma(shape=2.5, scale=10.4, size=n)         # mean 26
        charges = rng.normal(90.0, 27.0, size=n)
        tickets = rng.poisson(1.6, size=n)
        usage = rng.gamma(shape=3.0, scale=15.0, size=n)          # mean 45
        logins = rng.normal(14.0, 6.0, size=n)
        mtm = rng.binomial(1, 0.58, size=n)
        failures = rng.poisson(0.65, size=n)
        discount = rng.normal(9.0, 7.0, size=n)
    else:
        tenure = rng.gamma(shape=2.5, scale=12.0, size=n)         # mean 30
        charges = rng.normal(78.0, 26.0, size=n)
        tickets = rng.poisson(1.1, size=n)
        usage = rng.gamma(shape=3.0, scale=18.0, size=n)          # mean 54
        logins = rng.normal(17.0, 6.5, size=n)
        mtm = rng.binomial(1, 0.45, size=n)
        failures = rng.poisson(0.45, size=n)
        discount = rng.normal(12.0, 8.0, size=n)

    columns = {
        "tenure_months": np.clip(tenure, 0, 120),
        "monthly_charges": np.clip(charges, 15, 220),
        "support_tickets_90d": np.clip(tickets, 0, 12).astype(float),
        "usage_gb_30d": np.clip(usage, 0, 300),
        "login_days_30d": np.clip(np.round(logins), 0, 30),
        "month_to_month": mtm.astype(float),
        "payment_failures_12m": np.clip(failures, 0, 8).astype(float),
        "discount_pct": np.clip(discount, 0, 50),
    }
    X = np.column_stack([columns[name] for name in FEATURES])

    logit = np.full(n, TRUE_INTERCEPT, dtype=float)
    for j, name in enumerate(FEATURES):
        logit += TRUE_COEF[name] * X[:, j]
    # Centre the charge term so the intercept is interpretable: the raw
    # 0.018 * ~78 contributes ~+1.4 to every row. Subtract that constant.
    logit -= TRUE_COEF["monthly_charges"] * 78.0
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p).astype(int)
    return X, y


def rows_to_matrix(rows):
    """Validate a list of feature dicts and return an (n, 8) float matrix."""
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("rows must be a non-empty list of feature dicts")
    matrix = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {i}: expected a dict of features")
        missing = [f for f in FEATURES if f not in row]
        extra = [k for k in row if k not in FEATURES]
        if missing:
            raise ValueError(f"row {i}: missing features {missing}")
        if extra:
            raise ValueError(f"row {i}: unknown features {extra}")
        values = []
        for name in FEATURES:
            value = row[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"row {i}: {name} must be a number")
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"row {i}: {name} must be finite")
            lo, hi = FEATURE_RANGES[name]
            if not lo <= value <= hi:
                raise ValueError(f"row {i}: {name}={value} outside [{lo}, {hi}]")
            if name == "month_to_month" and value not in (0.0, 1.0):
                raise ValueError(f"row {i}: month_to_month must be 0 or 1")
            values.append(value)
        matrix.append(values)
    return np.asarray(matrix, dtype=float)


def matrix_to_rows(X):
    return [
        {name: float(X[i, j]) for j, name in enumerate(FEATURES)}
        for i in range(X.shape[0])
    ]
