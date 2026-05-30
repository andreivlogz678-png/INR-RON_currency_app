from __future__ import annotations

from pydantic import BaseModel, Field


class RetrainRequest(BaseModel):
    csv_path: str = "bnr_inr.csv"
    cv_splits: int = Field(default=5, ge=2, le=10)
    cv_test_size: int = Field(default=10, ge=1, le=60)
    backtest_size: int = Field(default=14, ge=5, le=60)
    max_candidates: int = Field(default=0, ge=0)


class ScrapeRequest(BaseModel):
    currency: str = "INR"
    data_start: str = "22/02/2020"
    output: str = "bnr_inr.csv"

