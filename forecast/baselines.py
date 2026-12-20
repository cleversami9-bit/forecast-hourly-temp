"""Forecasting baselines: the ones every real model has to beat.

Each function takes the observed history (a 1-D numpy array, hourly, oldest
first) and returns ``horizon`` future values. Nothing here looks at the future.
"""
from __future__ import annotations

import numpy as np

SEASON = 24  # one day of hourly data


def seasonal_naive(history: np.ndarray, horizon: int, season: int = SEASON) -> np.ndarray:
    """Repeat the same hour from the last observed day."""
    if len(history) < season:
        raise ValueError("history shorter than one season")
    last_day = history[-season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last_day, reps)[:horizon]


def climatology(history: np.ndarray, horizon: int, season: int = SEASON) -> np.ndarray:
    """Average each hour of day over the whole history, then repeat it."""
    if len(history) < season:
        raise ValueError("history shorter than one season")
    usable = len(history) - (len(history) % season)
    shaped = history[len(history) - usable:].reshape(-1, season)
    profile = shaped.mean(axis=0)
    reps = int(np.ceil(horizon / season))
    return np.tile(profile, reps)[:horizon]


def moving_average(history: np.ndarray, horizon: int, window: int = SEASON) -> np.ndarray:
    """Flat forecast: the mean of the last ``window`` observations."""
    if len(history) < window:
        raise ValueError("history shorter than the window")
    return np.full(horizon, history[-window:].mean())


def persistence(history: np.ndarray, horizon: int) -> np.ndarray:
    """Hold the last observed value."""
    if len(history) == 0:
        raise ValueError("empty history")
    return np.full(horizon, history[-1])


MODELS = {
    "persistence": persistence,
    "moving_average_24h": moving_average,
    "climatology": climatology,
    "seasonal_naive_24h": seasonal_naive,
}
