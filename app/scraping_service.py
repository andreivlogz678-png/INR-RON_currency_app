from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from app import crud
from app.database import DEFAULT_DB_PATH, get_connection, init_db
from scrape_bnr_inr import fetch_currency_table, parse_currency_table, save_csv


def import_csv_to_db(
    csv_path: str | Path = "bnr_inr.csv",
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    init_db(db_path)
    rows = parse_exchange_rate_csv(csv_path)
    with get_connection(db_path) as connection:
        result = crud.upsert_exchange_rates(connection, rows)
    return {"rows_read": len(rows), **result}


def scrape_and_import(
    *,
    currency: str = "INR",
    data_start: str = "22/02/2020",
    output: str | Path = "bnr_inr.csv",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    html = fetch_currency_table(currency, data_start)
    headers, rows = parse_currency_table(html)
    save_csv(headers, rows, Path(output))
    import_result = import_csv_to_db(output, db_path=db_path)
    return {
        "currency": currency,
        "csv_path": str(output),
        "scraped_rows": len(rows),
        **import_result,
    }


def parse_exchange_rate_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    output: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError("CSV must contain at least date and value columns.")

        for row_number, row in enumerate(reader, start=2):
            if len(row) < 2:
                continue
            date_text = row[0].strip()
            value_text = row[1].strip()
            if not date_text or not value_text:
                continue
            try:
                rate_date = pd.to_datetime(date_text, format="%d.%m.%Y").strftime("%Y-%m-%d")
                value = _to_float(value_text)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid rate row {row_number}: {row}") from exc

            output.append(
                {
                    "rate_date": rate_date,
                    "value": value,
                    "variation_abs": _parse_optional_float(row[2] if len(row) > 2 else None),
                    "variation_pct": _parse_optional_pct(row[3] if len(row) > 3 else None),
                    "source": "bnr",
                }
            )
    return output


def _to_float(value: str) -> float:
    return float(value.strip().replace(" ", "").replace(",", "."))


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    return _to_float(value)


def _parse_optional_pct(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip().replace("%", "")
    return _to_float(normalized)

