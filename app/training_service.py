from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from app import crud
from app.database import DEFAULT_DB_PATH, get_connection, init_db
from src.cv import make_time_series_folds
from src.data import last_calendar_months, load_inr_ron_series, select_backtest_window
from src.metrics import mae
from src.models import CVResult, candidate_grid, evaluate_candidate, fit_model, rolling_one_step_forecast
from src.reporting import write_reports


ProgressCallback = Callable[[str], None]


@dataclass
class TrainingPipelineResult:
    timestamp: str
    series_info: dict
    metrics: pd.DataFrame
    cv_results: list[CVResult]
    best_result: CVResult
    backtest_predictions: pd.DataFrame
    backtest_mae: float
    metadata: dict
    model_path: Path
    chart_path: Path
    reports_dir: Path

    def summary(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "best_model": self.best_result.candidate.label(),
            "best_model_params": self.best_result.candidate.params(),
            "cv_mae_mean": self.best_result.mae_mean,
            "cv_mae_std": self.best_result.mae_std,
            "backtest_mae": self.backtest_mae,
            "model_path": str(self.model_path),
            "chart_path": str(self.chart_path),
        }


def run_training_pipeline(
    *,
    csv_path: str | Path = "bnr_inr.csv",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    cv_splits: int = 5,
    cv_test_size: int = 10,
    backtest_size: int = 14,
    max_candidates: int = 0,
    progress: ProgressCallback | None = None,
) -> TrainingPipelineResult:
    csv_path = Path(csv_path)
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    series, series_info = load_inr_ron_series(csv_path)
    train_series, backtest_series = select_backtest_window(series, observations=backtest_size)
    folds = make_time_series_folds(
        len(train_series),
        n_splits=cv_splits,
        test_size=cv_test_size,
    )

    candidates = candidate_grid(len(train_series))
    if max_candidates and max_candidates > 0:
        candidates = candidates[:max_candidates]

    _emit(
        progress,
        f"Date incarcate: {series_info.rows_used} observatii ({series_info.start_date} - {series_info.end_date}).",
    )
    _emit(progress, f"Rulez TimeSeriesCV: {len(folds)} fold-uri, {len(candidates)} configuratii.")

    cv_results: list[CVResult] = []
    for index, candidate in enumerate(candidates, start=1):
        result = evaluate_candidate(train_series, folds, candidate)
        cv_results.append(result)
        status = "stabil" if result.stable else "instabil"
        _emit(
            progress,
            f"[{index}/{len(candidates)}] {candidate.label()} -> MAE={result.mae_mean:.8f}, {status}",
        )

    metrics = pd.DataFrame([result.as_dict() for result in cv_results])
    metrics = metrics.sort_values(["stable", "mae_mean", "mae_std"], ascending=[False, True, True])
    metrics.to_csv(reports_dir / "metrics.csv", index=False, encoding="utf-8")

    stable_metrics = metrics[(metrics["stable"] == True) & metrics["mae_mean"].notna()]  # noqa: E712
    if stable_metrics.empty:
        raise RuntimeError("Nu exista niciun model stabil. Verifica reports/metrics.csv pentru detalii.")

    best_label = stable_metrics.iloc[0]["label"]
    best_result = next(result for result in cv_results if result.candidate.label() == best_label)
    best_candidate = best_result.candidate
    _emit(progress, f"Model castigator: {best_candidate.label()}")

    backtest_predictions = rolling_one_step_forecast(
        train_series,
        backtest_series,
        best_candidate,
        intervals=True,
    )
    backtest_mae = mae(backtest_series, backtest_predictions["prediction"])

    prediction_export = backtest_predictions.copy()
    prediction_export["actual"] = backtest_series
    prediction_export["absolute_error"] = (
        prediction_export["actual"] - prediction_export["prediction"]
    ).abs()
    prediction_export.to_csv(reports_dir / "backtest_predictions.csv", encoding="utf-8")

    final_model = fit_model(series, best_candidate)
    model_path = models_dir / "best_model.pkl"
    with model_path.open("wb") as model_file:
        pickle.dump(final_model, model_file)

    timestamp = datetime.now(timezone.utc).isoformat()
    metadata = {
        "generated_at_utc": timestamp,
        "csv_path": str(csv_path),
        "series_info": series_info.__dict__,
        "best_model": best_candidate.params(),
        "best_model_label": best_candidate.label(),
        "cv_mae_mean": best_result.mae_mean,
        "cv_mae_std": best_result.mae_std,
        "backtest_mae": backtest_mae,
        "backtest_start": backtest_series.index.min().strftime("%Y-%m-%d"),
        "backtest_end": backtest_series.index.max().strftime("%Y-%m-%d"),
        "backtest_stable": bool(backtest_predictions.attrs.get("stable", True)),
        "backtest_stability_reasons": backtest_predictions.attrs.get("stability_reasons", ""),
    }
    with (models_dir / "best_model_metadata.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, ensure_ascii=False)

    recent_history = last_calendar_months(train_series, months=2)
    write_reports(
        series=series,
        recent_history=recent_history,
        backtest=backtest_series,
        predictions=backtest_predictions,
        metrics=metrics,
        output_dir=reports_dir,
    )

    _emit(progress, f"Backtest MAE: {backtest_mae:.8f}")
    return TrainingPipelineResult(
        timestamp=timestamp,
        series_info=series_info.__dict__,
        metrics=metrics,
        cv_results=cv_results,
        best_result=best_result,
        backtest_predictions=prediction_export,
        backtest_mae=backtest_mae,
        metadata=metadata,
        model_path=model_path,
        chart_path=reports_dir / "forecast_interactive.html",
        reports_dir=reports_dir,
    )


def persist_training_result(
    result: TrainingPipelineResult,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict:
    init_db(db_path)
    best_run_id: int | None = None
    inserted_runs = 0

    with get_connection(db_path) as connection:
        for cv_result in result.cv_results:
            candidate = cv_result.candidate
            is_winner = candidate.label() == result.best_result.candidate.label()
            hyperparameters_id = crud.upsert_hyperparameters(connection, candidate)
            run_id = crud.insert_run(
                connection,
                timestamp=result.timestamp,
                candidate=candidate,
                hyperparameters_id=hyperparameters_id,
                mae=cv_result.mae_mean,
                mae_std=cv_result.mae_std,
                backtest_mae=result.backtest_mae if is_winner else None,
                winner=is_winner,
                stable=cv_result.stable,
                stability_reasons=cv_result.stability_reasons,
                chart_path=result.chart_path if is_winner else None,
                model_path=result.model_path if is_winner else None,
                metadata=result.metadata if is_winner else None,
            )
            inserted_runs += 1
            crud.insert_mae_history(connection, run_id=run_id, scope="cv_mean", mae=cv_result.mae_mean)
            for fold_number, fold_mae in enumerate(cv_result.fold_mae, start=1):
                crud.insert_mae_history(
                    connection,
                    run_id=run_id,
                    scope="cv_fold",
                    fold_number=fold_number,
                    mae=fold_mae,
                )
            if is_winner:
                best_run_id = run_id
                crud.insert_mae_history(
                    connection,
                    run_id=run_id,
                    scope="backtest",
                    mae=result.backtest_mae,
                )
                crud.insert_forecasts(
                    connection,
                    run_id=run_id,
                    predictions=result.backtest_predictions,
                )

    return {
        "inserted_runs": inserted_runs,
        "best_run_id": best_run_id,
        **result.summary(),
    }


def train_and_persist(
    *,
    csv_path: str | Path = "bnr_inr.csv",
    db_path: str | Path = DEFAULT_DB_PATH,
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    cv_splits: int = 5,
    cv_test_size: int = 10,
    backtest_size: int = 14,
    max_candidates: int = 0,
    progress: ProgressCallback | None = None,
) -> dict:
    result = run_training_pipeline(
        csv_path=csv_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        cv_splits=cv_splits,
        cv_test_size=cv_test_size,
        backtest_size=backtest_size,
        max_candidates=max_candidates,
        progress=progress,
    )
    return persist_training_result(result, db_path=db_path)


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is None:
        return
    progress(message)

