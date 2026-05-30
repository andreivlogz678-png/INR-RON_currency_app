from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> float:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted must have the same shape.")
    return float(np.mean(np.abs(actual_values - predicted_values)))


def absolute_errors(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    aligned_actual, aligned_predicted = actual.align(predicted, join="inner")
    return (aligned_actual - aligned_predicted).abs().rename("absolute_error")

