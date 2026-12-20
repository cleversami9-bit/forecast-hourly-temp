"""Build the committed plots and the results page payload."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .backtest import rolling_origin  # noqa: E402
from .baselines import MODELS, seasonal_naive  # noqa: E402
from .data import load_series  # noqa: E402
from .metrics import mae  # noqa: E402

CSV = Path("data/cairo_hourly_temperature.csv")


def per_step_errors(series: np.ndarray, horizon: int, origins: int) -> dict:
    """MAE at each forecast step for every model, plus per-origin MAE."""
    last = len(series) - horizon
    first = last - (origins - 1) * horizon
    points = list(range(max(24 * 7, first), last + 1, horizon))
    errors = {name: [] for name in MODELS}
    for origin in points:
        history = series[:origin]
        actual = series[origin:origin + horizon]
        for name, fn in MODELS.items():
            errors[name].append(np.abs(actual - fn(history, horizon)))
    return {name: np.vstack(rows) for name, rows in errors.items()}, points


def plot_mae_by_horizon(errors: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    for name, matrix in errors.items():
        ax.plot(range(1, matrix.shape[1] + 1), matrix.mean(axis=0), label=name)
    ax.set_xlabel("forecast step (hours ahead)")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Error by forecast step — Cairo hourly temperature, 2025")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_example_week(series: np.ndarray, out: Path) -> float:
    """The last full week: what happened versus what seasonal naive predicted."""
    horizon = 24 * 7
    origin = len(series) - horizon
    actual = series[origin:]
    predicted = seasonal_naive(series[:origin], horizon)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    ax.plot(actual, label="observed", linewidth=1.4)
    ax.plot(predicted, label="seasonal naive (24h)", linewidth=1.1, linestyle="--")
    ax.set_xlabel("hour of the last week of 2025")
    ax.set_ylabel("temperature (°C)")
    ax.set_title("One week ahead: observed vs seasonal naive")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return mae(actual, predicted)


def plot_monthly(series: np.ndarray, out: Path) -> list[dict]:
    """MAE per month for the best baseline, computed day by day."""
    horizon = 24
    rows = []
    for month in range(12):
        start = 31 * 24 * month  # approximate month boundaries are fine for a chart
        rows.append((month, start))
    monthly = []
    for month in range(1, 13):
        begin = (month - 1) * 730
        end = begin + 730
        if end + horizon > len(series):
            break
        errors = []
        for origin in range(max(24 * 7, begin), end, horizon):
            errors.append(mae(series[origin:origin + horizon],
                              seasonal_naive(series[:origin], horizon)))
        monthly.append({"month": month, "mae": round(float(np.mean(errors)), 3),
                        "origins": len(errors)})

    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=150)
    ax.bar([row["month"] for row in monthly], [row["mae"] for row in monthly], color="#1b6b4f")
    ax.set_xlabel("month of 2025")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Seasonal naive, day-ahead MAE by month")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return monthly


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write plots and docs/results.json.")
    p.add_argument("--origins", type=int, default=120)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--docs", default="docs")
    args = p.parse_args(argv)

    stamps, series = load_series(CSV)
    docs = Path(args.docs)
    docs.mkdir(parents=True, exist_ok=True)

    summary = rolling_origin(series, horizon=args.horizon, origins=args.origins)
    errors, points = per_step_errors(series, args.horizon, args.origins)
    plot_mae_by_horizon(errors, docs / "mae_by_horizon.png")
    week_mae = plot_example_week(series, docs / "example_week.png")
    monthly = plot_monthly(series, docs / "monthly_mae.png")

    best = min(summary["models"], key=lambda name: summary["models"][name]["mae"])
    payload = {
        "rows": len(series),
        "first_timestamp": stamps[0].isoformat(),
        "last_timestamp": stamps[-1].isoformat(),
        "origins": summary["origins"],
        "horizon": summary["horizon"],
        "best_model": best,
        "models": summary["models"],
        "example_week_mae": round(week_mae, 3),
        "monthly": monthly,
        "source": "Open-Meteo archive API, Cairo (30.04N, 31.24E), 2025, hourly",
    }
    (docs / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"best_model": best, "models": summary["models"],
                      "example_week_mae": payload["example_week_mae"],
                      "monthly": monthly}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
