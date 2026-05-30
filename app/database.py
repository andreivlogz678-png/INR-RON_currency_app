from __future__ import annotations

import sqlite3
from pathlib import Path


DEFAULT_DB_PATH = Path("data") / "inr_ron.sqlite"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_type (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hyperparameters (
                id INTEGER PRIMARY KEY,
                model_type_id INTEGER NOT NULL,
                params_json TEXT NOT NULL,
                n INTEGER,
                p INTEGER,
                d INTEGER,
                q INTEGER,
                seasonal_p INTEGER,
                seasonal_d INTEGER,
                seasonal_q INTEGER,
                s INTEGER,
                trend TEXT,
                seasonal TEXT,
                seasonal_periods INTEGER,
                damped_trend INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(model_type_id, params_json),
                FOREIGN KEY(model_type_id) REFERENCES model_type(id)
            );

            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_type_id INTEGER NOT NULL,
                hyperparameters_id INTEGER NOT NULL,
                mae REAL NOT NULL,
                mae_std REAL,
                backtest_mae REAL,
                winner INTEGER NOT NULL DEFAULT 0,
                stable INTEGER NOT NULL DEFAULT 0,
                stability_reasons TEXT,
                chart_path TEXT,
                model_path TEXT,
                metadata_json TEXT,
                FOREIGN KEY(model_type_id) REFERENCES model_type(id),
                FOREIGN KEY(hyperparameters_id) REFERENCES hyperparameters(id)
            );

            CREATE TABLE IF NOT EXISTS exchange_rates (
                id INTEGER PRIMARY KEY,
                rate_date TEXT UNIQUE NOT NULL,
                value REAL NOT NULL,
                variation_abs REAL,
                variation_pct REAL,
                source TEXT NOT NULL DEFAULT 'bnr',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL,
                forecast_date TEXT NOT NULL,
                actual_value REAL,
                predicted_value REAL NOT NULL,
                absolute_error REAL,
                confidence_lower_95 REAL,
                confidence_upper_95 REAL,
                prediction_lower_95 REAL,
                prediction_upper_95 REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );

            CREATE TABLE IF NOT EXISTS mae_history (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL,
                scope TEXT NOT NULL,
                fold_number INTEGER,
                mae REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );

            CREATE INDEX IF NOT EXISTS idx_exchange_rates_date ON exchange_rates(rate_date);
            CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON runs(timestamp);
            CREATE INDEX IF NOT EXISTS idx_forecasts_run_date ON forecasts(run_id, forecast_date);
            """
        )
        _ensure_column(connection, "hyperparameters", "n", "INTEGER")
        _seed_model_types(connection)


def _seed_model_types(connection: sqlite3.Connection) -> None:
    now = _utc_now()
    rows = [
        ("ARIMA", "AutoRegressive Integrated Moving Average"),
        ("SARIMAX", "Seasonal ARIMA with optional exogenous variables"),
        ("ETS", "Exponential Smoothing"),
    ]
    connection.executemany(
        """
        INSERT OR IGNORE INTO model_type (name, description, created_at)
        VALUES (?, ?, ?)
        """,
        [(name, description, now) for name, description in rows],
    )


def _ensure_column(
    connection: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
) -> None:
    columns = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in columns:
        connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
