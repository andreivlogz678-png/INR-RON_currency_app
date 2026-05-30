from __future__ import annotations

from pathlib import Path

import pandas as pd


def require_plotly() -> None:
    try:
        import plotly.graph_objects  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "plotly is required for interactive reports. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


def write_reports(
    series: pd.Series,
    recent_history: pd.Series,
    backtest: pd.Series,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    require_plotly()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    write_forecast_chart(recent_history, backtest, predictions, output_path / "forecast_interactive.html")
    write_mae_by_model(metrics, output_path / "mae_by_model.html")
    write_cv_mae_evolution(metrics, output_path / "cv_mae_evolution.html")
    write_error_histogram(backtest, predictions, output_path / "error_histogram.html")
    write_residuals_over_time(backtest, predictions, output_path / "residuals_over_time.html")
    write_prediction_vs_actual(backtest, predictions, output_path / "prediction_vs_actual.html")


def write_forecast_chart(
    history: pd.Series,
    backtest: pd.Series,
    predictions: pd.DataFrame,
    output_file: str | Path,
) -> None:
    import plotly.graph_objects as go

    actual_recent = pd.concat([history, backtest]).sort_index()
    pred = predictions.reindex(backtest.index)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual_recent.index,
            y=actual_recent.values,
            mode="lines+markers",
            name="Istoric real INR/RON",
            line=dict(color="#1f4e79", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred.index,
            y=pred["prediction"],
            mode="lines+markers",
            name="Predictie one-step-ahead",
            line=dict(color="#d95f02", width=2),
            customdata=_custom_error_data(backtest, pred),
            hovertemplate=(
                "Data=%{x}<br>Predictie=%{y:.6f}<br>"
                "Real=%{customdata[0]:.6f}<br>Eroare abs=%{customdata[1]:.6f}<extra></extra>"
            ),
        )
    )
    _add_interval(fig, pred, "confidence", "Interval incredere 95%", "rgba(117,112,179,0.22)")
    _add_interval(fig, pred, "prediction", "Interval predictie 95%", "rgba(217,95,2,0.16)")
    fig.add_vrect(
        x0=backtest.index.min(),
        x1=backtest.index.max(),
        fillcolor="rgba(220,220,220,0.20)",
        line_width=0,
        annotation_text="Backtest",
        annotation_position="top left",
    )
    fig.update_layout(
        title="INR/RON - istoric 2 luni si prognoza retroactiva 2 saptamani",
        xaxis_title="Data",
        yaxis_title="INR/RON",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.write_html(str(output_file), include_plotlyjs="directory")


def write_mae_by_model(metrics: pd.DataFrame, output_file: str | Path) -> None:
    import plotly.express as px

    top = metrics.sort_values("mae_mean").head(20).copy()
    top["model"] = top["label"].str.slice(0, 90)
    fig = px.bar(
        top,
        x="mae_mean",
        y="model",
        color="stable",
        orientation="h",
        title="Top configuratii dupa MAE mediu CV",
        labels={"mae_mean": "MAE mediu", "model": "Model"},
    )
    fig.update_layout(template="plotly_white", yaxis=dict(autorange="reversed"))
    fig.write_html(str(output_file), include_plotlyjs="directory")


def write_cv_mae_evolution(metrics: pd.DataFrame, output_file: str | Path) -> None:
    import plotly.express as px

    rows: list[dict[str, object]] = []
    for _, row in metrics.sort_values("mae_mean").head(10).iterrows():
        fold_values = str(row.get("fold_mae", "")).split(";")
        for fold_number, value in enumerate(fold_values, start=1):
            if not value:
                continue
            rows.append({"fold": fold_number, "mae": float(value), "model": row["label"][:90]})
    frame = pd.DataFrame(rows)
    fig = px.line(
        frame,
        x="fold",
        y="mae",
        color="model",
        markers=True,
        title="Evolutia MAE pe fold-uri",
    )
    fig.update_layout(template="plotly_white", xaxis_title="Fold", yaxis_title="MAE")
    fig.write_html(str(output_file), include_plotlyjs="directory")


def write_error_histogram(backtest: pd.Series, predictions: pd.DataFrame, output_file: str | Path) -> None:
    import plotly.express as px

    errors = (backtest - predictions["prediction"]).rename("error")
    frame = pd.DataFrame({"error": errors, "absolute_error": errors.abs()})
    fig = px.histogram(
        frame,
        x="error",
        nbins=20,
        title="Histograma erorilor de predictie",
        labels={"error": "Eroare real - predictie"},
    )
    fig.update_layout(template="plotly_white")
    fig.write_html(str(output_file), include_plotlyjs="directory")


def write_residuals_over_time(backtest: pd.Series, predictions: pd.DataFrame, output_file: str | Path) -> None:
    import plotly.express as px

    residuals = (backtest - predictions["prediction"]).rename("residual")
    frame = residuals.reset_index()
    frame.columns = ["date", "residual"]
    fig = px.line(frame, x="date", y="residual", markers=True, title="Reziduuri in timp")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white", xaxis_title="Data", yaxis_title="Reziduu")
    fig.write_html(str(output_file), include_plotlyjs="directory")


def write_prediction_vs_actual(backtest: pd.Series, predictions: pd.DataFrame, output_file: str | Path) -> None:
    import plotly.express as px

    frame = pd.DataFrame({"actual": backtest, "prediction": predictions["prediction"]})
    fig = px.scatter(
        frame,
        x="actual",
        y="prediction",
        title="Valori reale vs predictii",
        labels={"actual": "Real", "prediction": "Predictie"},
    )
    min_value = float(frame.min().min())
    max_value = float(frame.max().max())
    fig.add_shape(
        type="line",
        x0=min_value,
        y0=min_value,
        x1=max_value,
        y1=max_value,
        line=dict(color="gray", dash="dash"),
    )
    fig.update_layout(template="plotly_white")
    fig.write_html(str(output_file), include_plotlyjs="directory")


def _add_interval(fig, predictions: pd.DataFrame, prefix: str, name: str, color: str) -> None:
    import plotly.graph_objects as go

    lower_col = f"{prefix}_lower_95"
    upper_col = f"{prefix}_upper_95"
    if lower_col not in predictions or upper_col not in predictions:
        return
    fig.add_trace(
        go.Scatter(
            x=predictions.index.tolist() + predictions.index[::-1].tolist(),
            y=predictions[upper_col].tolist() + predictions[lower_col][::-1].tolist(),
            fill="toself",
            fillcolor=color,
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=name,
        )
    )


def _custom_error_data(backtest: pd.Series, predictions: pd.DataFrame):
    actual = backtest.reindex(predictions.index)
    error = (actual - predictions["prediction"]).abs()
    return pd.concat([actual, error], axis=1).to_numpy()
