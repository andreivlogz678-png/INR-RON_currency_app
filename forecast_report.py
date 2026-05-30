from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data import last_calendar_months, load_inr_ron_series
from src.reporting import write_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerare grafice Plotly din predictiile si metricile deja salvate."
    )
    parser.add_argument("--csv", default="bnr_inr.csv", help="CSV-ul cu date INR/RON.")
    parser.add_argument("--reports-dir", default="reports", help="Directorul rapoartelor.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    predictions_path = reports_dir / "backtest_predictions.csv"
    metrics_path = reports_dir / "metrics.csv"

    if not predictions_path.exists():
        raise SystemExit(f"Nu exista {predictions_path}. Ruleaza mai intai train_models.py.")
    if not metrics_path.exists():
        raise SystemExit(f"Nu exista {metrics_path}. Ruleaza mai intai train_models.py.")

    series, _ = load_inr_ron_series(args.csv)
    predictions = pd.read_csv(predictions_path, parse_dates=["date"]).set_index("date")
    metrics = pd.read_csv(metrics_path)
    backtest = series.reindex(predictions.index).dropna()
    predictions = predictions.reindex(backtest.index)
    train_series = series.loc[series.index < backtest.index.min()]
    recent_history = last_calendar_months(train_series, months=2)

    write_reports(
        series=series,
        recent_history=recent_history,
        backtest=backtest,
        predictions=predictions,
        metrics=metrics,
        output_dir=reports_dir,
    )
    print(f"Rapoarte regenerate in: {reports_dir}")


if __name__ == "__main__":
    main()

