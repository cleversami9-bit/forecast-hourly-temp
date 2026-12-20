"""FastAPI service: day-ahead temperature forecast from the last observed day."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from forecast.backtest import rolling_origin
from forecast.baselines import MODELS, seasonal_naive
from forecast.data import load_series

CSV = Path("data/cairo_hourly_temperature.csv")
STAMPS, SERIES = load_series(CSV)

app = FastAPI(title="Cairo hourly temperature forecast", version="0.1.0",
              description="Seasonal-naive baseline measured against a full year of real hourly data.")


class Hour(BaseModel):
    timestamp: str
    temperature_c: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "hours": int(len(SERIES)),
            "first": STAMPS[0].isoformat(), "last": STAMPS[-1].isoformat()}


@app.get("/forecast", response_model=list[Hour])
def forecast(hours: int = 24) -> list[Hour]:
    """Next `hours` hours, using the same seasonal-naive rule the backtest scores."""
    if not 1 <= hours <= 72:
        hours = 24
    predicted = seasonal_naive(SERIES, hours)
    start = STAMPS[-1] + timedelta(hours=1)
    return [Hour(timestamp=(start + timedelta(hours=i)).isoformat(),
                 temperature_c=round(float(value), 1))
            for i, value in enumerate(predicted)]


@app.get("/backtest")
def backtest(origins: int = 30) -> dict:
    return rolling_origin(SERIES, horizon=24, origins=origins)
