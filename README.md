# forecast-hourly-temp

Four forecasting baselines for hourly temperature in Cairo, with committed plots,
a FastAPI endpoint and Docker:
a rolling-origin backtest over a full year of real hourly observations, one day
of forecasts at a time, sixty origins.

The point is the number at the bottom of the table. Before reaching for a
model, you need to know what "tomorrow is like today" scores. Here, it scores
1.17 °C MAE, and that is a hard baseline to beat.

## Results page

https://cleversami9-bit.github.io/forecast-hourly-temp/ — the backtest table,
error-by-forecast-step, the last week observed versus predicted, and monthly MAE.
Every plot and number on that page is written by `python -m forecast.report`
from the committed CSV; nothing is typed by hand.

## Service

```bash
pip install -r requirements.txt
uvicorn app:app --reload
curl -s 'localhost:8000/forecast?hours=6'    # next 6 hours, seasonal naive
curl -s 'localhost:8000/backtest?origins=30' # the same backtest, on demand
```

Docker: `docker build -t forecast . && docker run -p 8000:8000 forecast`
(the image rebuilds the plots at build time and serves the API).

## Data

`data/cairo_hourly_temperature.csv` — 8,760 hourly readings, 2025-01-01 00:00
through 2025-12-31 23:00, Africa/Cairo, latitude 30.04 / longitude 31.24.

Source: [Open-Meteo](https://open-meteo.com/) archive API, downloaded by
`fetch_data.py` on 2026-12-20. No key, no cleaning needed: the file has one
column of °C values and the script skips nulls. Re-fetch with:

```bash
python fetch_data.py --start 2025-01-01 --end 2025-12-31
```

## Results from an actual run

```bash
pip install -r requirements.txt
python -m forecast --horizon 24 --origins 60
```

```
8760 hours, 2025-01-01T00:00:00 .. 2025-12-31T23:00:00
rolling-origin backtest: 60 origins, horizon 24h

model                     MAE   RMSE  MAE@1h  MAE@12h  MAE@24h
persistence              3.27   3.92    0.61     4.69     1.07
moving_average_24h       3.22   3.68    2.32     2.99     1.97
climatology              5.29   5.47    4.32     5.55     4.63
seasonal_naive_24h       1.17   1.37    1.11     1.11     1.07  <- best
```

(MAE and RMSE in °C, averaged over origins.)

What the table says:

- **Seasonal naive wins**: "tomorrow at 14:00 looks like today at 14:00".
  Cairo has a strong, stable daily cycle, so repeating the last day is hard to
  beat at a 24-hour horizon.
- **Persistence** is excellent one hour ahead (0.61 °C) and poor around midday
  (4.69 °C), which is exactly the hour when temperature moves fastest.
- **Climatology** is the worst of the four: the monthly mean hides the daily
  swing, and 2025's actual days drift from the annual profile.

## What is real, what is not

- The data is real measured/analysed hourly temperature from Open-Meteo, and
  every number above comes from running the command on the committed CSV.
- The backtest is honest about time: each origin only sees data before it, the
  forecast window never overlaps the training window, and origins step forward
  one day at a time.
- There is **no machine-learning model here**. Four classic baselines, no
  ARIMA, no gradient boosting, no neural net. That is deliberate: this repo
  measures the floor that a future model has to clear.
- No weather features (humidity, wind, cloud cover), no spatial interpolation,
  no uncertainty intervals, and no trained model — the served forecast is the
  same seasonal-naive rule the backtest scores, so the API cannot be better than
  the table on the results page.

## Layout

```
fetch_data.py         download the year from Open-Meteo
forecast/baselines.py persistence, moving average, climatology, seasonal naive
forecast/backtest.py  rolling-origin loop and per-step errors
forecast/metrics.py   MAE, RMSE, MAPE
forecast/__main__.py  the CLI table
docs/                 results page, committed plots, results.json
app.py                FastAPI /forecast and /backtest
tests/                15 tests
```

## Tests

```bash
python -m pytest -q     # 15 tests
```

They check each baseline on synthetic series where the answer is known by
hand, the metric arithmetic, the backtest's origin counting and error handling,
that the committed CSV is a full year of hourly rows with no gaps, that
seasonal naive really beats persistence on this year, and both CLI modes.

CI runs the same command on Python 3.10 and 3.12.

## License

MIT.
