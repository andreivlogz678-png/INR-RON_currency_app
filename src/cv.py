from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimeSeriesFold:
    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_time_series_folds(
    n_samples: int,
    n_splits: int = 5,
    test_size: int = 10,
    min_train_size: int | None = None,
) -> list[TimeSeriesFold]:
    if n_samples < 40:
        raise ValueError("At least 40 observations are required for time-series CV.")

    test_size = max(1, test_size)
    max_possible = max(1, (n_samples - 20) // test_size)
    n_splits = max(2, min(n_splits, max_possible))

    if min_train_size is None:
        min_train_size = max(30, n_samples - n_splits * test_size)
    min_train_size = min(min_train_size, n_samples - n_splits * test_size)
    if min_train_size < 20:
        raise ValueError("Not enough observations for the requested CV configuration.")

    folds: list[TimeSeriesFold] = []
    for fold_index in range(n_splits):
        train_end = min_train_size + fold_index * test_size
        test_start = train_end
        test_end = min(test_start + test_size, n_samples)
        if test_end <= test_start:
            continue
        folds.append(
            TimeSeriesFold(
                fold=fold_index + 1,
                train_start=0,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds

