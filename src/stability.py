from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np


@dataclass(frozen=True)
class StabilityReport:
    stable: bool
    reasons: tuple[str, ...]


def combine_reports(*reports: StabilityReport) -> StabilityReport:
    reasons: list[str] = []
    stable = True
    for report in reports:
        stable = stable and report.stable
        reasons.extend(report.reasons)
    return StabilityReport(stable=stable, reasons=tuple(reasons))


def check_positive_finite_predictions(values: np.ndarray) -> StabilityReport:
    reasons: list[str] = []
    if not np.all(np.isfinite(values)):
        reasons.append("predictions contain non-finite values")
    if np.any(values <= 0):
        reasons.append("predictions contain non-positive values")
    return StabilityReport(stable=not reasons, reasons=tuple(reasons))


def check_statsmodels_result(result) -> StabilityReport:
    reasons: list[str] = []
    converged = result.mle_retvals.get("converged", True) if hasattr(result, "mle_retvals") else True
    if not converged:
        reasons.append("fit did not converge")

    for attr_name, label in (("arroots", "AR roots"), ("maroots", "MA roots")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            roots = getattr(result, attr_name, None)
        if roots is not None and len(roots):
            root_abs = np.abs(np.asarray(roots, dtype=complex))
            finite_root_abs = root_abs[np.isfinite(root_abs)]
            if len(finite_root_abs) and np.any(finite_root_abs <= 1.0):
                reasons.append(f"{label} indicate instability/invertibility risk")

    residuals = np.asarray(getattr(result, "resid", []), dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 5:
        reasons.append("too few finite residuals")
    elif float(np.std(residuals)) == 0.0:
        reasons.append("zero residual variance")

    return StabilityReport(stable=not reasons, reasons=tuple(reasons))


def check_exp_smoothing_result(result) -> StabilityReport:
    reasons: list[str] = []
    params = getattr(result, "params", {}) or {}
    for key, value in params.items():
        if key.startswith("smoothing_") and value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not 0.0 <= number <= 1.0:
                reasons.append(f"{key} outside [0, 1]")

    residuals = np.asarray(getattr(result, "resid", []), dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 5:
        reasons.append("too few finite residuals")
    elif float(np.std(residuals)) == 0.0:
        reasons.append("zero residual variance")

    return StabilityReport(stable=not reasons, reasons=tuple(reasons))
