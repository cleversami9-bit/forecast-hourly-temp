"""CLI: python -m forecast --csv data/cairo_hourly_temperature.csv"""
from __future__ import annotations

import argparse
import json

from .backtest import rolling_origin
from .data import load_series

DEFAULT_CSV = "data/cairo_hourly_temperature.csv"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rolling-origin backtest of hourly temperature baselines.")
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--horizon", type=int, default=24, help="hours ahead")
    p.add_argument("--origins", type=int, default=60, help="number of forecast origins")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    stamps, series = load_series(args.csv)
    summary = rolling_origin(series, horizon=args.horizon, origins=args.origins)
    summary["csv"] = args.csv
    summary["rows"] = len(series)
    summary["first_timestamp"] = stamps[0].isoformat()
    summary["last_timestamp"] = stamps[-1].isoformat()

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"{summary['rows']} hours, {summary['first_timestamp']} .. {summary['last_timestamp']}")
    print(f"rolling-origin backtest: {summary['origins']} origins, horizon {summary['horizon']}h\n")
    print(f"{'model':<22}{'MAE':>7}{'RMSE':>7}{'MAE@1h':>8}{'MAE@12h':>9}{'MAE@24h':>9}")
    best = min(summary["models"].items(), key=lambda kv: kv[1]["mae"])
    for name, m in summary["models"].items():
        flag = "  <- best" if name == best[0] else ""
        print(f"{name:<22}{m['mae']:>7.2f}{m['rmse']:>7.2f}{m['mae_h1']:>8.2f}"
              f"{m['mae_h12']:>9.2f}{m['mae_h24']:>9.2f}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
