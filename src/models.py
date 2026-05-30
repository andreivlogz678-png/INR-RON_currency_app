from __future__ import annotations

import itertools
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .metrics import mae
from .stability import (
    StabilityReport,
    check_exp_smoothing_result,
    check_positive_finite_predictions,
    check_statsmodels_result,
    combine_reports,
)


@dataclass(frozen=True)
class ModelCandidate:
    family: str
    order: tuple[int, int, int] | None = None
    seasonal_order: tuple[int, int, int, int] | None = None
    trend: str | None = None
    seasonal: str | None = None
    seasonal_periods: int | None = None
    damped_trend: bool | None = None

    def label(self) -> str:
        values = asdict(self)
        parts = [self.family]
        for key, value in values.items():
            if key == "family" or value is None:
                continue
            parts.append(f"{key}={value}")
        return " | ".join(parts)

    def params(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass
class FittedModel:
    candidate: ModelCandidate
    result: Any
    residual_std: float


@dataclass
class CVResult:
    candidate: ModelCandidate
    stable: bool
    stability_reasons: str
    mae_mean: float
    mae_std: float
    fold_mae: list[float]

    def as_dict(self) -> dict[str, Any]:
        data = self.candidate.params()
        data.update(
            {
                "label": self.candidate.label(),
                "stable": self.stable,
                "stability_reasons": self.stability_reasons,
                "mae_mean": self.mae_mean,
                "mae_std": self.mae_std,
                "fold_mae": ";".join(f"{value:.10f}" for value in self.fold_mae),
            }
        )
        return data


def require_statsmodels() -> None:
    try:
        import statsmodels  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "statsmodels is required for ARIMA, SARIMAX and Exponential Smoothing. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


def candidate_grid(series_length: int) -> list[ModelCandidate]:
    candidates: list[ModelCandidate] = []

    for p, d, q in itertools.product(range(0, 4), range(0, 2), range(0, 4)):
        if p == 0 and d == 0 and q == 0:
            continue
        candidates.append(ModelCandidate(family="ARIMA", order=(p, d, q)))

    seasonal_periods = [5]
    if series_length >= 220:
        seasonal_periods.append(21)

    for order in [(0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1)]:
        for seasonal_order in [(0, 0, 0, 5), (1, 0, 0, 5), (0, 0, 1, 5)]:
            candidates.append(
                ModelCandidate(family="SARIMAX", order=order, seasonal_order=seasonal_order)
            )
    if series_length >= 220:
        for order in [(1, 1, 1), (2, 1, 1)]:
            candidates.append(
                ModelCandidate(family="SARIMAX", order=order, seasonal_order=(1, 0, 0, 21))
            )

    for trend, damped in [(None, False), ("add", False), ("add", True)]:
        candidates.append(
            ModelCandidate(
                family="ETS",
                trend=trend,
                seasonal=None,
                damped_trend=damped if trend else False,
            )
        )

    for seasonal_period in seasonal_periods:
        if series_length >= seasonal_period * 2 + 20:
            for trend, damped in [(None, False), ("add", False), ("add", True)]:
                candidates.append(
                    ModelCandidate(
                        family="ETS",
                        trend=trend,
                        seasonal="add",
                        seasonal_periods=seasonal_period,
                        damped_trend=damped if trend else False,
                    )
                )

    return candidates


def fit_model(series: pd.Series, candidate: ModelCandidate) -> FittedModel:
    require_statsmodels()
    if candidate.family == "ARIMA":
        from statsmodels.tsa.arima.model import ARIMA

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ARIMA(
                series,
                order=candidate.order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit()
        residual_std = _residual_std(result)
        return FittedModel(candidate=candidate, result=result, residual_std=residual_std)

    if candidate.family == "SARIMAX":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = SARIMAX(
                series,
                order=candidate.order,
                seasonal_order=candidate.seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False)
        residual_std = _residual_std(result)
        return FittedModel(candidate=candidate, result=result, residual_std=residual_std)

    if candidate.family == "ETS":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ExponentialSmoothing(
                series,
                trend=candidate.trend,
                seasonal=candidate.seasonal,
                seasonal_periods=candidate.seasonal_periods,
                damped_trend=bool(candidate.damped_trend),
                initialization_method="estimated",
            ).fit(optimized=True, remove_bias=False)
        residual_std = _residual_std(result)
        return FittedModel(candidate=candidate, result=result, residual_std=residual_std)

    raise ValueError(f"Unsupported model family: {candidate.family}")


def rolling_one_step_forecast(
    train: pd.Series,
    test: pd.Series,
    candidate: ModelCandidate,
    intervals: bool = False,
) -> pd.DataFrame:
    if candidate.family in {"ARIMA", "SARIMAX"}:
        return _rolling_statsmodels(train, test, candidate, intervals=intervals)
    if candidate.family == "ETS":
        return _rolling_ets(train, test, candidate, intervals=intervals)
    raise ValueError(f"Unsupported model family: {candidate.family}")


def evaluate_candidate(series: pd.Series, folds, candidate: ModelCandidate) -> CVResult:
    fold_scores: list[float] = []
    reasons: list[str] = []
    stable = True

    for fold in folds:
        train = series.iloc[fold.train_start : fold.train_end]
        test = series.iloc[fold.test_start : fold.test_end]
        try:
            predictions = rolling_one_step_forecast(train, test, candidate)
            fold_scores.append(mae(test, predictions["prediction"]))
            stable = stable and bool(predictions.attrs.get("stable", True))
            fold_reason = predictions.attrs.get("stability_reasons")
            if fold_reason:
                reasons.append(f"fold {fold.fold}: {fold_reason}")
        except Exception as exc:  # noqa: BLE001
            stable = False
            reasons.append(f"fold {fold.fold}: {type(exc).__name__}: {exc}")
            break

    if not fold_scores:
        return CVResult(
            candidate=candidate,
            stable=False,
            stability_reasons="; ".join(reasons) or "no valid folds",
            mae_mean=float("inf"),
            mae_std=float("inf"),
            fold_mae=[],
        )

    return CVResult(
        candidate=candidate,
        stable=stable,
        stability_reasons="; ".join(reasons),
        mae_mean=float(np.mean(fold_scores)),
        mae_std=float(np.std(fold_scores, ddof=0)),
        fold_mae=fold_scores,
    )


def _rolling_statsmodels(
    train: pd.Series,
    test: pd.Series,
    candidate: ModelCandidate,
    intervals: bool,
) -> pd.DataFrame:
    numeric_train = train.reset_index(drop=True)
    fitted = fit_model(numeric_train, candidate)
    result = fitted.result
    base_stability = check_statsmodels_result(result)

    rows: list[dict[str, float]] = []
    for step, (date, actual) in enumerate(test.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = result.get_forecast(steps=1)
        mean = float(np.asarray(forecast.predicted_mean)[0])
        se_mean = float(np.asarray(getattr(forecast, "se_mean", [np.nan]))[0])
        row = {"prediction": mean}
        if intervals:
            ci = np.asarray(forecast.conf_int(alpha=0.05))[0]
            lower_mean = float(ci[0])
            upper_mean = float(ci[1])
            if np.isfinite(se_mean):
                pred_width = 1.96 * float(np.sqrt(se_mean**2 + fitted.residual_std**2))
            else:
                pred_width = 1.96 * fitted.residual_std
            row.update(
                {
                    "confidence_lower_95": lower_mean,
                    "confidence_upper_95": upper_mean,
                    "prediction_lower_95": mean - pred_width,
                    "prediction_upper_95": mean + pred_width,
                }
            )
        rows.append({"date": date, **row})
        next_index = len(numeric_train) + step
        endog_name = getattr(result.model.data.orig_endog, "name", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = result.append(pd.Series([actual], index=[next_index], name=endog_name), refit=False)

    output = pd.DataFrame(rows).set_index("date")
    pred_stability = check_positive_finite_predictions(output["prediction"].to_numpy())
    stability = combine_reports(base_stability, pred_stability)
    output.attrs["stable"] = stability.stable
    output.attrs["stability_reasons"] = "; ".join(stability.reasons)
    return output


def _rolling_ets(
    train: pd.Series,
    test: pd.Series,
    candidate: ModelCandidate,
    intervals: bool,
) -> pd.DataFrame:
    history = train.copy()
    rows: list[dict[str, float]] = []
    stability_reports: list[StabilityReport] = []

    for date, actual in test.items():
        fitted = fit_model(history, candidate)
        stability_reports.append(check_exp_smoothing_result(fitted.result))
        prediction = float(fitted.result.forecast(1).iloc[0])
        row = {"prediction": prediction}
        if intervals:
            n = max(len(history), 1)
            mean_width = 1.96 * fitted.residual_std / float(np.sqrt(n))
            pred_width = 1.96 * fitted.residual_std
            row.update(
                {
                    "confidence_lower_95": prediction - mean_width,
                    "confidence_upper_95": prediction + mean_width,
                    "prediction_lower_95": prediction - pred_width,
                    "prediction_upper_95": prediction + pred_width,
                }
            )
        rows.append({"date": date, **row})
        history = pd.concat([history, pd.Series([actual], index=[date])])

    output = pd.DataFrame(rows).set_index("date")
    pred_stability = check_positive_finite_predictions(output["prediction"].to_numpy())
    stability = combine_reports(*stability_reports, pred_stability)
    output.attrs["stable"] = stability.stable
    output.attrs["stability_reasons"] = "; ".join(stability.reasons)
    return output


def _residual_std(result) -> float:
    residuals = np.asarray(getattr(result, "resid", []), dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 2:
        return 0.0
    return float(np.std(residuals, ddof=1))
