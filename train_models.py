from __future__ import annotations

import argparse
from pathlib import Path

from app.training_service import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tuneaza, evalueaza si reantreneaza modele INR/RON one-step-ahead."
    )
    parser.add_argument("--csv", default="bnr_inr.csv", help="CSV-ul cu date INR/RON.")
    parser.add_argument("--models-dir", default="models", help="Director pentru modelul salvat.")
    parser.add_argument("--reports-dir", default="reports", help="Director pentru rapoarte.")
    parser.add_argument("--cv-splits", type=int, default=5, help="Numar fold-uri TimeSeriesCV.")
    parser.add_argument("--cv-test-size", type=int, default=10, help="Observatii per fold CV.")
    parser.add_argument("--backtest-size", type=int, default=10, help="Observatii pentru backtest.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Limiteaza numarul de candidati pentru rulare rapida; 0 inseamna tot grid-ul.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_training_pipeline(
        csv_path=Path(args.csv),
        models_dir=Path(args.models_dir),
        reports_dir=Path(args.reports_dir),
        cv_splits=args.cv_splits,
        cv_test_size=args.cv_test_size,
        backtest_size=args.backtest_size,
        max_candidates=args.max_candidates,
        progress=print,
    )
    print(f"Model salvat: {result.model_path}")
    print(f"Rapoarte salvate in: {result.reports_dir}")


if __name__ == "__main__":
    main()
