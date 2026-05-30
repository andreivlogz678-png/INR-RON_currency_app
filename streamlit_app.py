from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


DEFAULT_API_URL = "http://127.0.0.1:8000"


st.set_page_config(page_title="INR/RON Forecast", layout="wide")


def main() -> None:
    st.title("INR/RON Forecast")
    api_url = st.sidebar.text_input("FastAPI URL", value=DEFAULT_API_URL).rstrip("/")
    st.sidebar.caption("Porneste backend-ul inainte de actiuni: uvicorn app.api:app --reload")

    health = _get_json(api_url, "/health", fallback={})
    if health.get("status") != "ok":
        st.warning("Backend-ul nu raspunde. Porneste FastAPI si reincarca pagina.")
        st.stop()

    _render_actions(api_url)
    _render_kpis(api_url)
    _render_training_summary(api_url)
    _render_rates_table(api_url)
    _render_forecast_chart(api_url)


def _render_actions(api_url: str) -> None:
    st.subheader("Actiuni")
    col_scrape, col_train = st.columns([1, 1])

    with col_scrape:
        if st.button("Scrape date valutare", use_container_width=True):
            with st.spinner("Actualizez datele valutare..."):
                response = _post_json(api_url, "/rates/scrape", payload={})
            if response.get("error"):
                st.error(response["error"])
            else:
                st.success(
                    f"Date actualizate: {response.get('inserted', 0)} noi, "
                    f"{response.get('updated', 0)} actualizate."
                )
                st.cache_data.clear()

    with col_train:
        with st.expander("Optiuni reantrenare", expanded=False):
            cv_splits = st.number_input("Fold-uri CV", min_value=2, max_value=10, value=5)
            cv_test_size = st.number_input("Observatii per fold", min_value=1, max_value=60, value=10)
            backtest_size = st.number_input("Backtest business days", min_value=5, max_value=60, value=14)
            max_candidates = st.number_input("Max candidati (0 = tot)", min_value=0, max_value=100, value=0)

        if st.button("Reantreneaza toate modelele", use_container_width=True):
            payload = {
                "csv_path": "bnr_inr.csv",
                "cv_splits": int(cv_splits),
                "cv_test_size": int(cv_test_size),
                "backtest_size": int(backtest_size),
                "max_candidates": int(max_candidates),
            }
            with st.spinner("Rulez tuning, validare temporala si selectie model..."):
                response = _post_json(api_url, "/models/retrain", payload=payload)
            if response.get("error"):
                st.error(response["error"])
            else:
                summary = response.get("summary", {})
                st.success(f"Model castigator: {summary.get('best_model')}")
                with st.expander("Log reantrenare"):
                    for line in response.get("log", []):
                        st.text(line)
                st.cache_data.clear()


def _render_kpis(api_url: str) -> None:
    latest = _get_json(api_url, "/rates/latest", fallback={})
    best = _get_json(api_url, "/models/best", fallback={})

    col_rate, col_date, col_model, col_mae = st.columns(4)
    col_rate.metric("Ultimul curs INR/RON", _fmt_float(latest.get("value"), digits=6))
    col_date.metric("Data curs", latest.get("rate_date", "-"))
    col_model.metric("Model castigator", best.get("model_name", "-"))
    col_mae.metric("Backtest MAE", _fmt_float(best.get("backtest_mae"), digits=8))


def _render_training_summary(api_url: str) -> None:
    st.subheader("Sumar antrenare modele")
    runs = _get_json(api_url, "/models/runs?limit=200", fallback=[])
    if not runs:
        st.info("Nu exista rulari de training salvate in baza de date.")
        return

    frame = pd.DataFrame(runs)
    frame["hyperparameters"] = frame["hyperparameters"].apply(lambda value: json.dumps(value, ensure_ascii=False))
    visible = frame[
        [
            "timestamp",
            "model_name",
            "hyperparameters",
            "mae",
            "mae_std",
            "backtest_mae",
            "stable",
            "winner",
        ]
    ]
    st.dataframe(visible, use_container_width=True, hide_index=True)


def _render_rates_table(api_url: str) -> None:
    st.subheader("Istoric curs valutar")
    limit = st.slider("Numar randuri afisate", min_value=20, max_value=1000, value=200, step=20)
    rates = _get_json(api_url, f"/rates?limit={limit}", fallback=[])
    if not rates:
        st.info("Nu exista cursuri valutare in baza de date.")
        return
    frame = pd.DataFrame(rates)
    st.dataframe(frame, use_container_width=True, hide_index=True)


def _render_forecast_chart(api_url: str) -> None:
    st.subheader("Istoric si prognoza one-step-ahead")
    rates = _get_json(api_url, "/rates?limit=80", fallback=[])
    forecasts = _get_json(api_url, "/forecasts/latest?limit=14", fallback=[])
    if not rates or not forecasts:
        st.info("Graficul va fi disponibil dupa prima reantrenare salvata.")
        return

    rates_frame = pd.DataFrame(rates)
    rates_frame["rate_date"] = pd.to_datetime(rates_frame["rate_date"])
    rates_frame = rates_frame.sort_values("rate_date")

    forecasts_frame = pd.DataFrame(forecasts)
    forecasts_frame["forecast_date"] = pd.to_datetime(forecasts_frame["forecast_date"])
    forecasts_frame = forecasts_frame.sort_values("forecast_date")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rates_frame["rate_date"],
            y=rates_frame["value"],
            mode="lines+markers",
            name="Istoric INR/RON",
            line=dict(color="#1f4e79", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecasts_frame["forecast_date"],
            y=forecasts_frame["predicted_value"],
            mode="lines+markers",
            name="Predictie one-step-ahead",
            line=dict(color="#d95f02", width=2),
        )
    )
    _add_interval(
        fig,
        forecasts_frame,
        lower="confidence_lower_95",
        upper="confidence_upper_95",
        name="Interval incredere 95%",
        color="rgba(117,112,179,0.22)",
    )
    _add_interval(
        fig,
        forecasts_frame,
        lower="prediction_lower_95",
        upper="prediction_upper_95",
        name="Interval predictie 95%",
        color="rgba(217,95,2,0.16)",
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Data",
        yaxis_title="INR/RON",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def _add_interval(
    fig: go.Figure,
    frame: pd.DataFrame,
    *,
    lower: str,
    upper: str,
    name: str,
    color: str,
) -> None:
    if lower not in frame or upper not in frame:
        return
    fig.add_trace(
        go.Scatter(
            x=frame["forecast_date"].tolist() + frame["forecast_date"][::-1].tolist(),
            y=frame[upper].tolist() + frame[lower][::-1].tolist(),
            fill="toself",
            fillcolor=color,
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=name,
        )
    )


@st.cache_data(ttl=30)
def _get_json(api_url: str, path: str, fallback: Any) -> Any:
    try:
        response = requests.get(f"{api_url}{path}", timeout=15)
        if response.status_code == 404:
            return fallback
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return fallback


def _post_json(api_url: str, path: str, payload: dict) -> dict:
    try:
        response = requests.post(f"{api_url}{path}", json=payload, timeout=1800)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = getattr(exc.response, "text", str(exc)) if getattr(exc, "response", None) else str(exc)
        return {"error": detail}


def _fmt_float(value: Any, *, digits: int) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    main()

