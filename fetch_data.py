"""Download one year of hourly temperature for Cairo from Open-Meteo.

Open-Meteo's archive API is free and needs no key. Run this if you want to
refresh data/cairo_hourly_temperature.csv; the committed file was produced by
this script on 2026-12-20.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 30.0444, 31.2357          # Cairo


def fetch(start: str, end: str) -> list[tuple[str, float]]:
    query = urllib.parse.urlencode({
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "hourly": "temperature_2m", "timezone": "Africa/Cairo",
    })
    with urllib.request.urlopen(f"{URL}?{query}", timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    times = payload["hourly"]["time"]
    temps = payload["hourly"]["temperature_2m"]
    return [(t, v) for t, v in zip(times, temps) if v is not None]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--out", default="data/cairo_hourly_temperature.csv")
    args = p.parse_args()

    rows = fetch(args.start, args.end)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "temperature_c"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
