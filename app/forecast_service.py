from __future__ import annotations

from pathlib import Path

from app import crud
from app.database import DEFAULT_DB_PATH, get_connection


def get_latest_chart_path(db_path: str | Path = DEFAULT_DB_PATH) -> dict | None:
    with get_connection(db_path) as connection:
        best = crud.get_best_run(connection)
    if not best:
        return None
    return {
        "run_id": best["id"],
        "chart_path": best.get("chart_path"),
        "model_name": best.get("model_name"),
        "backtest_mae": best.get("backtest_mae"),
    }


def get_latest_forecast_rows(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    limit: int = 14,
) -> list[dict]:
    with get_connection(db_path) as connection:
        return crud.get_latest_forecasts(connection, limit=limit)

