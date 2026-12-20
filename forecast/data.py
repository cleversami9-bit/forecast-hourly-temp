"""Load the committed hourly CSV."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np


def load_series(path: str | Path) -> tuple[list[datetime], np.ndarray]:
    """Return (timestamps, values) from a two-column CSV with a header."""
    stamps: list[datetime] = []
    values: list[float] = []
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            stamps.append(datetime.fromisoformat(row["timestamp"]))
            values.append(float(row["temperature_c"]))
    if not values:
        raise ValueError(f"no rows in {path}")
    return stamps, np.asarray(values, dtype=float)
