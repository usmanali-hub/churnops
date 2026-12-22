import numpy as np
import pytest

from churnops.data import generate, matrix_to_rows
from churnops.model import Scorer, evaluate, load_model, save_model


def test_models_beat_majority_baseline(trained):
    _, report = trained
    base = report["metrics"]["majority_baseline"]
    assert base["roc_auc"] == pytest.approx(0.5)
    for name in ("logistic_regression", "gradient_boosting"):
        m = report["metrics"][name]
        assert m["roc_auc"] > base["roc_auc"] + 0.15
        assert m["pr_auc"] > base["pr_auc"] + 0.15
        assert m["brier"] < base["brier"]
        assert m["f1"] > base["f1"]


def test_metrics_in_valid_ranges(trained):
    _, report = trained
    for m in report["metrics"].values():
        for key in ("roc_auc", "pr_auc", "precision", "recall", "f1",
                    "brier", "predicted_positive_rate"):
            assert 0.0 <= m[key] <= 1.0


def test_split_sizes_and_stratification(trained):
    _, report = trained
    assert report["n_train"] + report["n_test"] == report["n"]
    assert abs(report["train_prevalence"]
               - report["test_prevalence"]) < 0.02


def test_evaluate_perfect_and_useless():
    y = np.array([0, 0, 1, 1])
    perfect = evaluate(y, np.array([0.01, 0.02, 0.98, 0.99]))
    assert perfect["roc_auc"] == 1.0 and perfect["f1"] == 1.0
    constant = evaluate(y, np.full(4, 0.5))
    assert constant["roc_auc"] == pytest.approx(0.5)


def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluate([0, 1], [0.5])
    with pytest.raises(ValueError):
        evaluate([0, 1], [0.4, 0.6], threshold=1.0)


def test_threshold_behaviour(scorer):
    X, _ = generate(n=200, seed=5)
    rows = matrix_to_rows(X)
    low = Scorer(scorer.model, threshold=0.1).score_rows(rows)
    high = Scorer(scorer.model, threshold=0.9).score_rows(rows)
    assert sum(r["churn_label"] for r in low) > \
        sum(r["churn_label"] for r in high)
    # Probabilities themselves do not depend on the threshold.
    assert [r["churn_probability"] for r in low] == \
        [r["churn_probability"] for r in high]


def test_scorer_rejects_bad_threshold(scorer):
    with pytest.raises(ValueError):
        Scorer(scorer.model, threshold=0.0)
    with pytest.raises(ValueError):
        Scorer(scorer.model, threshold=1.5)


def test_high_risk_row_scores_above_low_risk(scorer):
    base = {
        "tenure_months": 60, "monthly_charges": 50, "support_tickets_90d": 0,
        "usage_gb_30d": 120, "login_days_30d": 28, "month_to_month": 0,
        "payment_failures_12m": 0, "discount_pct": 30,
    }
    risky = {
        "tenure_months": 1, "monthly_charges": 180, "support_tickets_90d": 6,
        "usage_gb_30d": 2, "login_days_30d": 1, "month_to_month": 1,
        "payment_failures_12m": 4, "discount_pct": 0,
    }
    low, high = scorer.score_rows([base, risky])
    assert high["churn_probability"] > low["churn_probability"] + 0.3
    assert high["churn_label"] == 1 and low["churn_label"] == 0


def test_save_load_round_trip(trained, tmp_path, sample_row):
    fitted, _ = trained
    path = save_model(fitted["gradient_boosting"], tmp_path / "m.pkl")
    payload = load_model(path)
    assert payload["threshold"] == 0.5
    restored = Scorer.from_file(path)
    direct = Scorer(fitted["gradient_boosting"])
    assert restored.score_rows([sample_row]) == \
        direct.score_rows([sample_row])


def test_load_model_rejects_foreign_pickle(tmp_path):
    import pickle
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(ValueError):
        load_model(path)
