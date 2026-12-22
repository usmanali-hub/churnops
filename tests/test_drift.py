import numpy as np
import pytest

from churnops.data import generate
from churnops.drift import drift_report, ks_statistic, psi, status_for


def test_psi_zero_for_identical():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x.copy()) == pytest.approx(0.0, abs=1e-9)


def test_psi_small_for_same_distribution():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=4000), rng.normal(size=4000)
    assert psi(ref, cur) < 0.1


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=4000)
    cur = rng.normal(1.5, 1, size=4000)
    assert psi(ref, cur) > 0.2


def test_psi_binary_feature():
    rng = np.random.default_rng(0)
    ref = rng.binomial(1, 0.45, size=4000).astype(float)
    cur = rng.binomial(1, 0.75, size=4000).astype(float)
    assert psi(ref, cur) > 0.2
    same = rng.binomial(1, 0.45, size=4000).astype(float)
    assert psi(ref, same) < 0.1


def test_psi_rejects_empty_and_nonfinite():
    with pytest.raises(ValueError):
        psi([], [1.0])
    with pytest.raises(ValueError):
        psi([1.0, np.nan], [1.0, 2.0])


def test_ks_bounds_and_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=2000)
    assert ks_statistic(ref, ref.copy()) == 0.0
    assert ks_statistic(ref, rng.normal(2, 1, size=2000)) > 0.5
    assert 0.0 <= ks_statistic(ref, rng.normal(size=2000)) <= 1.0


def test_status_thresholds():
    assert status_for(0.05) == "stable"
    assert status_for(0.15) == "watch"
    assert status_for(0.25) == "alert"


def test_drift_report_quiet_without_shift():
    ref, _ = generate(n=2000, seed=7)
    cur, _ = generate(n=2000, seed=8, shifted=False)
    report = drift_report(ref, cur)
    assert report["alert"] is False
    assert report["max_psi"] < 0.2


def test_drift_report_alerts_on_shift():
    ref, _ = generate(n=2000, seed=7)
    cur, _ = generate(n=2000, seed=8, shifted=True)
    report = drift_report(ref, cur)
    assert report["alert"] is True
    assert len(report["alert_features"]) >= 1
    flagged = [k for k, v in report["per_feature"].items()
               if v["status"] in ("watch", "alert")]
    assert len(flagged) >= 3
    assert report["max_psi"] > 0.2
    for entry in report["per_feature"].values():
        assert 0.0 <= entry["ks"] <= 1.0


def test_drift_report_rejects_bad_shapes():
    with pytest.raises(ValueError):
        drift_report(np.zeros((10, 3)), np.zeros((10, 3)))
    with pytest.raises(ValueError):
        drift_report(np.zeros(10), np.zeros(10))
