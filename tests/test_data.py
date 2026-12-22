import numpy as np
import pytest

from churnops.data import FEATURES, generate, matrix_to_rows, rows_to_matrix


def test_generate_shape_and_labels():
    X, y = generate(n=500, seed=1)
    assert X.shape == (500, len(FEATURES))
    assert set(np.unique(y)) <= {0, 1}


def test_generate_deterministic_same_seed():
    X1, y1 = generate(n=300, seed=42)
    X2, y2 = generate(n=300, seed=42)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_generate_differs_with_seed():
    X1, _ = generate(n=300, seed=1)
    X2, _ = generate(n=300, seed=2)
    assert not np.allclose(X1, X2)


def test_generate_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        generate(n=0)


def test_churn_rate_plausible():
    _, y = generate(n=6000, seed=42)
    assert 0.10 < y.mean() < 0.45


def test_known_drivers_direction():
    # Month-to-month and support tickets raise churn in the true rule;
    # long tenure lowers it. The generated data must show that.
    X, y = generate(n=8000, seed=3)
    idx = {name: j for j, name in enumerate(FEATURES)}
    mtm = X[:, idx["month_to_month"]] == 1
    assert y[mtm].mean() > y[~mtm].mean() + 0.05
    tickets = X[:, idx["support_tickets_90d"]]
    assert y[tickets >= 3].mean() > y[tickets == 0].mean() + 0.05
    tenure = X[:, idx["tenure_months"]]
    assert y[tenure > 60].mean() < y[tenure < 6].mean()


def test_shifted_window_moves_features_and_churn():
    X_ref, y_ref = generate(n=4000, seed=7)
    X_cur, y_cur = generate(n=4000, seed=8, shifted=True)
    idx = {name: j for j, name in enumerate(FEATURES)}
    assert X_cur[:, idx["monthly_charges"]].mean() > \
        X_ref[:, idx["monthly_charges"]].mean() + 10
    assert X_cur[:, idx["month_to_month"]].mean() > \
        X_ref[:, idx["month_to_month"]].mean() + 0.1
    assert y_cur.mean() > y_ref.mean()


def test_rows_round_trip(sample_row):
    X = rows_to_matrix([sample_row])
    assert matrix_to_rows(X)[0] == pytest.approx(sample_row)


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("tenure_months"),
    lambda r: r.update(extra_feature=1.0),
    lambda r: r.update(tenure_months="old"),
    lambda r: r.update(tenure_months=float("nan")),
    lambda r: r.update(tenure_months=float("inf")),
    lambda r: r.update(monthly_charges=-5.0),
    lambda r: r.update(login_days_30d=31),
    lambda r: r.update(month_to_month=0.5),
    lambda r: r.update(month_to_month=True),
])
def test_rows_to_matrix_rejects_invalid(sample_row, mutate):
    row = dict(sample_row)
    mutate(row)
    with pytest.raises(ValueError):
        rows_to_matrix([row])


def test_rows_to_matrix_rejects_empty_and_non_dict():
    with pytest.raises(ValueError):
        rows_to_matrix([])
    with pytest.raises(ValueError):
        rows_to_matrix([["not", "a", "dict"]])
