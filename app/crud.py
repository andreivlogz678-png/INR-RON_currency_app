from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.models import ModelCandidate


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def get_model_type_id(connection: sqlite3.Connection, name: str) -> int:
    row = connection.execute("SELECT id FROM model_type WHERE name = ?", (name,)).fetchone()
    if row is None:
        now = utc_now()
        cursor = connection.execute(
            "INSERT INTO model_type (name, description, created_at) VALUES (?, ?, ?)",
            (name, None, now),
        )
        return int(cursor.lastrowid)
    return int(row["id"])


def upsert_hyperparameters(
    connection: sqlite3.Connection,
    candidate: ModelCandidate,
) -> int:
    model_type_id = get_model_type_id(connection, candidate.family)
    params = candidate.params()
    params_json = json.dumps(params, ensure_ascii=False, sort_keys=True)
    normalized = _normalize_params(candidate)
    now = utc_now()
    connection.execute(
        """
        INSERT OR IGNORE INTO hyperparameters (
            model_type_id, params_json, n, p, d, q, seasonal_p, seasonal_d, seasonal_q, s, trend, seasonal,
            seasonal_periods, damped_trend, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            model_type_id,
            params_json,
            normalized.get("n"),
            normalized.get("p"),
            normalized.get("d"),
            normalized.get("q"),
            normalized.get("seasonal_p"),
            normalized.get("seasonal_d"),
            normalized.get("seasonal_q"),
            normalized.get("s"),
            normalized.get("trend"),
            normalized.get("seasonal"),
            normalized.get("seasonal_periods"),
            normalized.get("damped_trend"),
            now,
        ),
    )
    row = connection.execute(
        """
        SELECT id FROM hyperparameters
        WHERE model_type_id = ? AND params_json = ?
        """,
        (model_type_id, params_json),
    ).fetchone()
    return int(row["id"])


def insert_run(
    connection: sqlite3.Connection,
    *,
    timestamp: str,
    candidate: ModelCandidate,
    hyperparameters_id: int,
    mae: float,
    mae_std: float | None,
    backtest_mae: float | None,
    winner: bool,
    stable: bool,
    stability_reasons: str | None,
    chart_path: str | Path | None,
    model_path: str | Path | None,
    metadata: dict[str, Any] | None,
) -> int:
    model_type_id = get_model_type_id(connection, candidate.family)
    cursor = connection.execute(
        """
        INSERT INTO runs (
            timestamp, model_type_id, hyperparameters_id, mae, mae_std, backtest_mae,
            winner, stable, stability_reasons, chart_path, model_path, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            timestamp,
            model_type_id,
            hyperparameters_id,
            float(mae),
            None if mae_std is None else float(mae_std),
            None if backtest_mae is None else float(backtest_mae),
            int(winner),
            int(stable),
            stability_reasons,
            None if chart_path is None else str(chart_path),
            None if model_path is None else str(model_path),
            None if metadata is None else json.dumps(metadata, ensure_ascii=False),
        ),
    )
    return int(cursor.lastrowid)


def insert_mae_history(
    connection: sqlite3.Connection,
    *,
    run_id: int,
    scope: str,
    mae: float,
    fold_number: int | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO mae_history (run_id, scope, fold_number, mae, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (run_id, scope, fold_number, float(mae), utc_now()),
    )


def insert_forecasts(
    connection: sqlite3.Connection,
    *,
    run_id: int,
    predictions: pd.DataFrame,
) -> None:
    now = utc_now()
    rows = []
    for forecast_date, row in predictions.iterrows():
        actual = row.get("actual")
        predicted = row.get("prediction")
        if pd.isna(predicted):
            continue
        rows.append(
            (
                run_id,
                pd.Timestamp(forecast_date).strftime("%Y-%m-%d"),
                _none_if_na(actual),
                float(predicted),
                _none_if_na(row.get("absolute_error")),
                _none_if_na(row.get("confidence_lower_95")),
                _none_if_na(row.get("confidence_upper_95")),
                _none_if_na(row.get("prediction_lower_95")),
                _none_if_na(row.get("prediction_upper_95")),
                now,
            )
        )
    connection.executemany(
        """
        INSERT INTO forecasts (
            run_id, forecast_date, actual_value, predicted_value, absolute_error,
            confidence_lower_95, confidence_upper_95, prediction_lower_95,
            prediction_upper_95, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def upsert_exchange_rates(
    connection: sqlite3.Connection,
    rows: list[dict[str, Any]],
) -> dict[str, int]:
    now = utc_now()
    inserted = 0
    updated = 0
    for row in rows:
        existing = connection.execute(
            "SELECT id, value, variation_abs, variation_pct FROM exchange_rates WHERE rate_date = ?",
            (row["rate_date"],),
        ).fetchone()
        values = (
            row["rate_date"],
            float(row["value"]),
            row.get("variation_abs"),
            row.get("variation_pct"),
            row.get("source", "bnr"),
            now,
            now,
        )
        if existing is None:
            connection.execute(
                """
                INSERT INTO exchange_rates (
                    rate_date, value, variation_abs, variation_pct, source, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            inserted += 1
        else:
            connection.execute(
                """
                UPDATE exchange_rates
                SET value = ?, variation_abs = ?, variation_pct = ?, source = ?, updated_at = ?
                WHERE rate_date = ?
                """,
                (
                    float(row["value"]),
                    row.get("variation_abs"),
                    row.get("variation_pct"),
                    row.get("source", "bnr"),
                    now,
                    row["rate_date"],
                ),
            )
            updated += 1
    return {"inserted": inserted, "updated": updated}


def get_rates(
    connection: sqlite3.Connection,
    *,
    limit: int = 200,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    where = []
    params: list[Any] = []
    if start_date:
        where.append("rate_date >= ?")
        params.append(start_date)
    if end_date:
        where.append("rate_date <= ?")
        params.append(end_date)
    sql = "SELECT rate_date, value, variation_abs, variation_pct, source FROM exchange_rates"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY rate_date DESC LIMIT ?"
    params.append(limit)
    rows = connection.execute(sql, params).fetchall()
    return rows_to_dicts(rows)


def get_latest_rate(connection: sqlite3.Connection) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT rate_date, value, variation_abs, variation_pct, source
        FROM exchange_rates
        ORDER BY rate_date DESC
        LIMIT 1
        """
    ).fetchone()
    return None if row is None else dict(row)


def get_runs(connection: sqlite3.Connection, limit: int = 100) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT
            runs.id,
            runs.timestamp,
            model_type.name AS model_name,
            hyperparameters.params_json,
            runs.mae,
            runs.mae_std,
            runs.backtest_mae,
            runs.winner,
            runs.stable,
            runs.stability_reasons,
            runs.chart_path,
            runs.model_path
        FROM runs
        JOIN model_type ON model_type.id = runs.model_type_id
        JOIN hyperparameters ON hyperparameters.id = runs.hyperparameters_id
        ORDER BY runs.timestamp DESC, runs.winner DESC, runs.mae ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    output = rows_to_dicts(rows)
    for row in output:
        row["hyperparameters"] = json.loads(row.pop("params_json"))
        row["winner"] = bool(row["winner"])
        row["stable"] = bool(row["stable"])
    return output


def get_best_run(connection: sqlite3.Connection) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT
            runs.id,
            runs.timestamp,
            model_type.name AS model_name,
            hyperparameters.params_json,
            runs.mae,
            runs.mae_std,
            runs.backtest_mae,
            runs.winner,
            runs.stable,
            runs.stability_reasons,
            runs.chart_path,
            runs.model_path,
            runs.metadata_json
        FROM runs
        JOIN model_type ON model_type.id = runs.model_type_id
        JOIN hyperparameters ON hyperparameters.id = runs.hyperparameters_id
        WHERE runs.winner = 1
        ORDER BY runs.timestamp DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["hyperparameters"] = json.loads(result.pop("params_json"))
    result["metadata"] = json.loads(result["metadata_json"]) if result.get("metadata_json") else None
    result.pop("metadata_json", None)
    result["winner"] = bool(result["winner"])
    result["stable"] = bool(result["stable"])
    return result


def get_latest_forecasts(connection: sqlite3.Connection, limit: int = 14) -> list[dict[str, Any]]:
    best_run = get_best_run(connection)
    if best_run is None:
        return []
    rows = connection.execute(
        """
        SELECT
            forecast_date,
            actual_value,
            predicted_value,
            absolute_error,
            confidence_lower_95,
            confidence_upper_95,
            prediction_lower_95,
            prediction_upper_95
        FROM forecasts
        WHERE run_id = ?
        ORDER BY forecast_date DESC
        LIMIT ?
        """,
        (best_run["id"], limit),
    ).fetchall()
    return list(reversed(rows_to_dicts(rows)))


def _normalize_params(candidate: ModelCandidate) -> dict[str, Any]:
    output: dict[str, Any] = {}
    if candidate.order is not None:
        output.update({"p": candidate.order[0], "d": candidate.order[1], "q": candidate.order[2]})
    if candidate.seasonal_order is not None:
        output.update(
            {
                "seasonal_p": candidate.seasonal_order[0],
                "seasonal_d": candidate.seasonal_order[1],
                "seasonal_q": candidate.seasonal_order[2],
                "s": candidate.seasonal_order[3],
            }
        )
    if candidate.trend is not None:
        output["trend"] = candidate.trend
    if candidate.seasonal is not None:
        output["seasonal"] = candidate.seasonal
    if candidate.seasonal_periods is not None:
        output["seasonal_periods"] = candidate.seasonal_periods
    if candidate.damped_trend is not None:
        output["damped_trend"] = int(bool(candidate.damped_trend))
    return output


def _none_if_na(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
