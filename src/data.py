from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SeriesInfo:
    rows_loaded: int
    rows_used: int
    start_date: str
    end_date: str
    duplicate_dates_removed: int
    inferred_business_day_ratio: float


def _to_float(value: str) -> float:
    normalized = value.strip().replace(" ", "").replace(",", ".")
    return float(normalized)


def load_inr_ron_series(csv_path: str | Path) -> tuple[pd.Series, SeriesInfo]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    records: list[tuple[pd.Timestamp, float]] = []
    rows_loaded = 0

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError("CSV must contain at least date and INR/RON value columns.")

        for row_number, row in enumerate(reader, start=2):
            rows_loaded += 1
            if len(row) < 2:
                continue
            raw_date = row[0].strip()
            raw_value = row[1].strip()
            if not raw_date or not raw_value:
                continue
            try:
                date = pd.to_datetime(raw_date, format="%d.%m.%Y")
                value = _to_float(raw_value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid CSV data at row {row_number}: {row}") from exc
            if value <= 0:
                raise ValueError(f"INR/RON value must be positive at row {row_number}: {value}")
            records.append((date, value))

    if not records:
        raise ValueError("No valid INR/RON observations were found in the CSV.")

    frame = pd.DataFrame(records, columns=["date", "value"])
    before_dedup = len(frame)
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    duplicate_dates_removed = before_dedup - len(frame)
    frame = frame.set_index("date")

    series = frame["value"].astype(float)
    series.name = "INR_RON"

    business_days = pd.bdate_range(series.index.min(), series.index.max())
    business_day_ratio = len(series.index.intersection(business_days)) / max(len(series), 1)

    info = SeriesInfo(
        rows_loaded=rows_loaded,
        rows_used=len(series),
        start_date=series.index.min().strftime("%Y-%m-%d"),
        end_date=series.index.max().strftime("%Y-%m-%d"),
        duplicate_dates_removed=duplicate_dates_removed,
        inferred_business_day_ratio=business_day_ratio,
    )
    return series, info


def select_backtest_window(series: pd.Series, observations: int = 10) -> tuple[pd.Series, pd.Series]:
    if len(series) <= observations + 30:
        observations = max(5, min(observations, len(series) // 5))
    if len(series) <= observations:
        raise ValueError("Not enough observations for a holdout/backtest window.")
    return series.iloc[:-observations], series.iloc[-observations:]


def last_calendar_months(series: pd.Series, months: int = 2) -> pd.Series:
    cutoff = series.index.max() - pd.DateOffset(months=months)
    recent = series.loc[series.index >= cutoff]
    return recent if len(recent) >= 5 else series.tail(45)

