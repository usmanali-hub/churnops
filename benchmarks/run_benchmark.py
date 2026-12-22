"""Benchmark: model metrics vs baseline, drift both ways, scoring latency.

Writes benchmarks/results.json and prints a summary. Latency/throughput
are wall-clock on the machine that runs this; treat them as order-of-
magnitude, not a serving guarantee.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from churnops.data import generate  # noqa: E402
from churnops.drift import drift_report  # noqa: E402
from churnops.model import Scorer, train_all  # noqa: E402

SEED = 42
N = 6000
DRIFT_N = 2000
DRIFT_SEED = 7


def latency(scorer, X):
    # Single-row latency over 500 rows (the online path).
    rows = X[:500]
    times_ms = []
    for i in range(len(rows)):
        start = time.perf_counter()
        scorer.predict_proba_matrix(rows[i:i + 1])
        times_ms.append((time.perf_counter() - start) * 1000.0)
    # Batch throughput on 5,000 rows, best of 5 runs.
    batch, _ = generate(n=5000, seed=99)
    best = min(
        _time_batch(scorer, batch) for _ in range(5)
    )
    return {
        "single_row_mean_ms": float(np.mean(times_ms)),
        "single_row_p95_ms": float(np.percentile(times_ms, 95)),
        "single_row_n": int(len(rows)),
        "batch_rows": int(len(batch)),
        "batch_best_seconds": float(best),
        "batch_rows_per_second": float(len(batch) / best),
    }


def _time_batch(scorer, batch):
    start = time.perf_counter()
    scorer.predict_proba_matrix(batch)
    return time.perf_counter() - start


def main() -> int:
    fitted, report = train_all(n=N, seed=SEED)
    scorer = Scorer(fitted["logistic_regression"])

    reference_X, _ = generate(n=DRIFT_N, seed=DRIFT_SEED)
    same_X, _ = generate(n=DRIFT_N, seed=DRIFT_SEED + 1, shifted=False)
    shifted_X, shifted_y = generate(n=DRIFT_N, seed=DRIFT_SEED + 1,
                                    shifted=True)

    X_all, _ = generate(n=N, seed=SEED)
    results = {
        "config": {"n": N, "seed": SEED, "drift_n": DRIFT_N,
                   "drift_seed": DRIFT_SEED,
                   "data": "seeded synthetic, no real customer data"},
        "split": {k: report[k] for k in
                  ("n_train", "n_test", "train_prevalence",
                   "test_prevalence")},
        "metrics": report["metrics"],
        "drift_unshifted": drift_report(reference_X, same_X),
        "drift_shifted": drift_report(reference_X, shifted_X),
        "shifted_window_churn_rate": float(shifted_y.mean()),
        "latency": latency(scorer, X_all),
    }
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")

    print(f"train {report['n_train']} / test {report['n_test']}, "
          f"test churn rate {report['test_prevalence']:.3f}")
    for name, m in report["metrics"].items():
        print(f"{name:22s} ROC-AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}"
              f"  P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}"
              f"  Brier {m['brier']:.4f}")
    for label in ("drift_unshifted", "drift_shifted"):
        d = results[label]
        print(f"{label:22s} max PSI {d['max_psi']:.4f} "
              f"({d['worst_feature']}), alert={d['alert']}, "
              f"alert features={d['alert_features']}")
    lat = results["latency"]
    print(f"latency: mean {lat['single_row_mean_ms']:.3f} ms, "
          f"p95 {lat['single_row_p95_ms']:.3f} ms per row; "
          f"batch {lat['batch_rows_per_second']:,.0f} rows/s")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
