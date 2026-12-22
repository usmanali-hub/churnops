"""CLI: train / score / drift / serve. All output is JSON on stdout."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .data import FEATURES, generate, rows_to_matrix
from .drift import drift_report
from .model import Scorer, save_model, train_all
from .serving import serve

SERVED_MODEL = "logistic_regression"


def _read_rows(path):
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="") as fh:
            return [
                {k: float(v) for k, v in row.items() if k in FEATURES}
                for row in csv.DictReader(fh)
            ]
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "rows" in data:
        data = data["rows"]
    if isinstance(data, dict):
        data = [data]
    return data


def cmd_train(args) -> int:
    fitted, report = train_all(n=args.n, seed=args.seed)
    save_model(
        fitted[SERVED_MODEL], args.out,
        metadata={"seed": args.seed, "n": args.n,
                  "test_metrics": report["metrics"][SERVED_MODEL]},
    )
    print(json.dumps({"saved": str(args.out), "served_model": SERVED_MODEL,
                      **report}, indent=2))
    return 0


def cmd_score(args) -> int:
    scorer = Scorer.from_file(args.model)
    rows = _read_rows(args.input)
    print(json.dumps({"predictions": scorer.score_rows(rows)}, indent=2))
    return 0


def cmd_drift(args) -> int:
    if args.reference and args.current:
        reference_X = rows_to_matrix(_read_rows(args.reference))
        current_X = rows_to_matrix(_read_rows(args.current))
    elif args.reference or args.current:
        raise SystemExit("--reference and --current must be given together")
    else:
        # Demo windows from the synthetic generator: reference is the
        # training distribution; current is same-distribution or shifted.
        reference_X, _ = generate(n=args.n, seed=args.seed)
        current_X, _ = generate(n=args.n, seed=args.seed + 1,
                                shifted=args.shifted)
    report = drift_report(reference_X, current_X)
    print(json.dumps(report, indent=2))
    return 2 if report["alert"] else 0


def cmd_serve(args) -> int:
    scorer = Scorer.from_file(args.model)
    print(f"serving on http://{args.host}:{args.port} (Ctrl+C to stop)",
          file=sys.stderr)
    serve(scorer, host=args.host, port=args.port)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="churnops")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train models, save served model pickle")
    p.add_argument("--out", default="model.pkl")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("score", help="batch-score a JSON or CSV file of rows")
    p.add_argument("--model", default="model.pkl")
    p.add_argument("--input", required=True)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("drift", help="PSI/KS drift report (exit 2 on alert)")
    p.add_argument("--reference", help="JSON/CSV rows; omit for demo windows")
    p.add_argument("--current", help="JSON/CSV rows; omit for demo windows")
    p.add_argument("--shifted", action="store_true",
                   help="demo mode: use the shifted current window")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("serve", help="stdlib HTTP server: POST /predict")
    p.add_argument("--model", default="model.pkl")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
