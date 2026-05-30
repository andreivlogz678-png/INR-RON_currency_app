from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from app import crud
from app.database import DEFAULT_DB_PATH, get_connection, init_db
from app.forecast_service import get_latest_chart_path, get_latest_forecast_rows
from app.schemas import RetrainRequest, ScrapeRequest
from app.scraping_service import import_csv_to_db, scrape_and_import
from app.training_service import train_and_persist


DB_PATH = DEFAULT_DB_PATH
CSV_PATH = Path("bnr_inr.csv")

app = FastAPI(title="INR/RON Forecast API", version="1.0.0")


@app.on_event("startup")
def startup() -> None:
    init_db(DB_PATH)
    with get_connection(DB_PATH) as connection:
        latest = crud.get_latest_rate(connection)
    if latest is None and CSV_PATH.exists():
        import_csv_to_db(CSV_PATH, db_path=DB_PATH)


@app.get("/health")
def health() -> dict:
    init_db(DB_PATH)
    with get_connection(DB_PATH) as connection:
        latest = crud.get_latest_rate(connection)
    return {"status": "ok", "database": str(DB_PATH), "latest_rate": latest}


@app.get("/rates")
def rates(
    limit: int = Query(default=200, ge=1, le=5000),
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    with get_connection(DB_PATH) as connection:
        return crud.get_rates(
            connection,
            limit=limit,
            start_date=start_date,
            end_date=end_date,
        )


@app.get("/rates/latest")
def latest_rate() -> dict:
    with get_connection(DB_PATH) as connection:
        latest = crud.get_latest_rate(connection)
    if latest is None:
        raise HTTPException(status_code=404, detail="Nu exista cursuri valutare in baza de date.")
    return latest


@app.post("/rates/import-csv")
def import_rates_from_csv(csv_path: str = "bnr_inr.csv") -> dict:
    try:
        return import_csv_to_db(csv_path, db_path=DB_PATH)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/rates/scrape")
def scrape_rates(request: ScrapeRequest) -> dict:
    try:
        return scrape_and_import(
            currency=request.currency,
            data_start=request.data_start,
            output=request.output,
            db_path=DB_PATH,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/models/retrain")
def retrain_models(request: RetrainRequest) -> dict:
    messages: list[str] = []
    try:
        summary = train_and_persist(
            csv_path=request.csv_path,
            db_path=DB_PATH,
            cv_splits=request.cv_splits,
            cv_test_size=request.cv_test_size,
            backtest_size=request.backtest_size,
            max_candidates=request.max_candidates,
            progress=messages.append,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"summary": summary, "log": messages[-25:]}


@app.get("/models/runs")
def model_runs(limit: int = Query(default=100, ge=1, le=1000)) -> list[dict]:
    with get_connection(DB_PATH) as connection:
        return crud.get_runs(connection, limit=limit)


@app.get("/models/best")
def best_model() -> dict:
    with get_connection(DB_PATH) as connection:
        best = crud.get_best_run(connection)
    if best is None:
        raise HTTPException(status_code=404, detail="Nu exista inca un model castigator.")
    return best


@app.get("/forecasts/latest")
def latest_forecasts(limit: int = Query(default=14, ge=1, le=60)) -> list[dict]:
    return get_latest_forecast_rows(db_path=DB_PATH, limit=limit)


@app.get("/charts/latest")
def latest_chart() -> dict:
    chart = get_latest_chart_path(DB_PATH)
    if chart is None:
        raise HTTPException(status_code=404, detail="Nu exista grafic pentru modelul castigator.")
    return chart


@app.get("/charts/latest/html")
def latest_chart_html() -> FileResponse:
    chart = get_latest_chart_path(DB_PATH)
    if chart is None or not chart.get("chart_path"):
        raise HTTPException(status_code=404, detail="Nu exista grafic pentru modelul castigator.")
    path = Path(chart["chart_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Fisierul grafic nu exista: {path}")
    return FileResponse(path, media_type="text/html")

