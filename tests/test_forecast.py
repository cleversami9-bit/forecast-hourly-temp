import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forecast import (climatology, load_series, mae, mape, moving_average,
                      persistence, rmse, rolling_origin, seasonal_naive)
from forecast.baselines import MODELS

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "cairo_hourly_temperature.csv"


def test_seasonal_naive_repeats_the_last_day():
    history = np.arange(48, dtype=float)
    forecast = seasonal_naive(history, horizon=30)
    assert list(forecast[:24]) == list(np.arange(24, 48))
    assert list(forecast[24:]) == list(np.arange(24, 30))


def test_seasonal_naive_needs_one_season():
    with pytest.raises(ValueError):
        seasonal_naive(np.arange(10, dtype=float), horizon=5)


def test_climatology_uses_the_hour_of_day_profile():
    profile = np.arange(24, dtype=float)
    history = np.tile(profile, 5)
    forecast = climatology(history, horizon=24)
    assert np.allclose(forecast, profile)


def test_moving_average_is_flat():
    forecast = moving_average(np.array([1.0, 2.0, 3.0, 4.0]), horizon=3, window=4)
    assert np.allclose(forecast, 2.5)


def test_persistence_holds_the_last_value():
    assert np.allclose(persistence(np.array([5.0, 7.0]), horizon=4), 7.0)
    with pytest.raises(ValueError):
        persistence(np.array([]), horizon=2)


def test_metrics_hand_computed():
    actual = np.array([10.0, 12.0])
    predicted = np.array([11.0, 10.0])
    assert mae(actual, predicted) == 1.5
    assert rmse(actual, predicted) == pytest.approx(1.5811, abs=1e-4)
    assert mape(actual, predicted) == pytest.approx(13.333, abs=1e-2)


def test_mape_skips_zeros():
    assert mape(np.array([0.0, 10.0]), np.array([5.0, 8.0])) == pytest.approx(20.0)


def test_rolling_origin_returns_every_model_and_the_requested_number_of_origins():
    series = np.tile(np.arange(24, dtype=float), 30) + np.arange(720) * 0.01
    summary = rolling_origin(series, horizon=24, origins=5, warmup=48)
    assert summary["origins"] == 5
    assert set(summary["models"]) == set(MODELS)
    for metrics in summary["models"].values():
        assert metrics["mae"] > 0
        assert metrics["rmse"] >= metrics["mae"] * 0.9


def test_rolling_origin_rejects_a_short_series():
    with pytest.raises(ValueError):
        rolling_origin(np.arange(50, dtype=float), horizon=24, warmup=48)


def test_committed_csv_is_one_year_of_hours():
    stamps, series = load_series(CSV)
    assert len(series) == 8760
    assert len(stamps) == 8760
    assert stamps[0].hour == 0
    assert 0 < series.min() < series.max() < 55
    gaps = {(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])}
    assert gaps == {3600.0}, "expected hourly, no gaps"


def test_seasonal_naive_beats_persistence_on_the_real_year():
    _, series = load_series(CSV)
    summary = rolling_origin(series, horizon=24, origins=30)
    assert summary["models"]["seasonal_naive_24h"]["mae"] < summary["models"]["persistence"]["mae"]


def test_cli_prints_a_table_and_json():
    out = subprocess.run([sys.executable, "-m", "forecast", "--origins", "10"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert "seasonal_naive_24h" in out.stdout
    out_json = subprocess.run([sys.executable, "-m", "forecast", "--origins", "10", "--json"],
                              cwd=ROOT, capture_output=True, text=True, check=True)
    payload = json.loads(out_json.stdout)
    assert payload["origins"] == 10
    assert payload["rows"] == 8760


def test_report_writes_plots_and_payload(tmp_path):
    from forecast.report import main as report_main
    report_main(["--origins", "10", "--docs", str(tmp_path)])
    for name in ("mae_by_horizon.png", "example_week.png", "monthly_mae.png", "results.json"):
        assert (tmp_path / name).exists(), f"missing {name}"
        assert (tmp_path / name).stat().st_size > 1000
    payload = json.loads((tmp_path / "results.json").read_text())
    assert payload["best_model"] in payload["models"]
    assert payload["rows"] == 8760


def test_committed_results_page_payload():
    payload = json.loads((ROOT / "docs" / "results.json").read_text())
    assert payload["rows"] == 8760
    assert len(payload["models"]) == 4
    assert payload["models"][payload["best_model"]]["mae"] < 2.0


def test_api_forecast_and_backtest():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["hours"] == 8760
    forecast = client.get("/forecast?hours=5").json()
    assert len(forecast) == 5
    assert all(-5 < row["temperature_c"] < 55 for row in forecast)
    assert client.get("/backtest?origins=4").json()["origins"] == 4
