"""Rolling-origin backtest: forecast, score, step forward, repeat."""
from __future__ import annotations

import numpy as np

from .baselines import MODELS
from .metrics import mae, rmse


def rolling_origin(series: np.ndarray, horizon: int = 24, origins: int = 60,
                   models: dict | None = None, warmup: int = 24 * 7) -> dict:
    """Score every baseline from the last ``origins`` days, stepping one day at a time."""
    models = models or MODELS
    if len(series) < warmup + horizon:
        raise ValueError("series too short for this warmup and horizon")

    last_origin = len(series) - horizon
    first_origin = max(warmup, last_origin - (origins - 1) * horizon)
    origin_points = list(range(first_origin, last_origin + 1, horizon))

    results = {name: {"mae": [], "rmse": [], "mae_by_step": []} for name in models}
    for origin in origin_points:
        history = series[:origin]
        actual = series[origin:origin + horizon]
        for name, fn in models.items():
            predicted = fn(history, horizon)
            results[name]["mae"].append(mae(actual, predicted))
            results[name]["rmse"].append(rmse(actual, predicted))
            results[name]["mae_by_step"].append(np.abs(actual - predicted))

    summary = {"horizon": horizon, "origins": len(origin_points), "models": {}}
    for name, rows in results.items():
        by_step = np.vstack(rows["mae_by_step"])
        summary["models"][name] = {
            "mae": round(float(np.mean(rows["mae"])), 3),
            "rmse": round(float(np.mean(rows["rmse"])), 3),
            "mae_h1": round(float(by_step[:, 0].mean()), 3),
            "mae_h12": round(float(by_step[:, 11].mean()), 3),
            "mae_h24": round(float(by_step[:, -1].mean()), 3),
        }
    return summary
