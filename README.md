# ARIMA vs. Naive Baselines on Daily Prices

**Can a standard forecasting model beat "tomorrow's price = today's price"?**
This small Python lesson fits an ARIMA(1,1,1) model to daily closing prices and
scores it against two simple guesses. It works for crypto and for stocks. A
**separate logistic map** shows how a tiny change at the start can grow large.
The map does not enter the price forecast.

![Left: simulated daily closes with the last 20 closes held out, ARIMA one-step forecasts and the previous close. Right: two logistic-map trajectories](docs/crypto-demo.png)

In the simulated crypto example, ARIMA does slightly worse than repeating the
last close. This is the last part of the output:

```text
One-step holdout: 2024-06-09 to 2024-06-28 (20 closes; model fitted once, before the holdout)
  ARIMA: MAE=614.84, RMSE=738.06
  Previous close: MAE=575.69, RMSE=722.75
  Drift: MAE=571.57, RMSE=719.58
  MAE ratio, ARIMA / previous close: 1.068 (about 1.00 means no skill over repeating the last close)
```

## Quick start

Use **Python 3.12, 3.13 or 3.14** (the commands below use 3.12). Installing dependencies requires internet access; the
synthetic example and tests run locally afterward.

```sh
git clone https://github.com/0xmrpinheiro/chaos-theory-crypto-dynamics.git
cd chaos-theory-crypto-dynamics
```

**macOS / Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python crypto_prediction.py --sample --holdout 20 --plot crypto-demo.png
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe crypto_prediction.py --sample --holdout 20 --plot crypto-demo.png
```

Open `crypto-demo.png` to see the two experiments side by side. Both the input
prices and the logistic-map values in the offline example are synthetic. Add
`--asset equity` for a simulated stock instead.

## Run on historical daily bars

With the virtual environment active:

```sh
python crypto_prediction.py --ticker BTC-USD --start 2020-01-01 --end 2025-01-01 --holdout 20
python crypto_prediction.py --asset equity --ticker AAPL --start 2020-01-01 --end 2025-01-01 --holdout 20
python crypto_prediction.py --csv prices.csv --holdout 20
```

The ticker commands download **historical daily prices** from Yahoo Finance, not
a live stream. The end date is exclusive and defaults to today. `--asset` picks
the market rules:

| | `--asset crypto` (default) | `--asset equity` |
| --- | --- | --- |
| Days | Every UTC day; a missing day is an error | Weekends and holidays may be missing |
| Date of a bar | The UTC day | The date as written |
| Downloaded prices | Not adjusted | Adjusted for splits and dividends |

A CSV needs `Date`, `Open`, `High`, `Low`, and `Close` columns, ISO dates and one
bar per day. Errors name the dates to fix. The script never fills gaps. With
`--asset equity` it cannot tell a holiday from a day that was lost, so check long
gaps yourself.

## What the outputs mean

| Output | How to read it |
| --- | --- |
| Recent ATR | A simple average of the latest 14 true ranges by default. It includes both gaps from the previous close, and the first bar uses only high minus low. The output also shows ATR as a percentage of the final close. |
| ARIMA forecast | ARIMA(1,1,1) fits closing prices only, scaled by the final available close and converted back to price units. The forecast starts after the last input bar. A flat series returns a flat forecast. |
| Logistic map | Two unitless trajectories with nearby starting points. The sequence neither predicts prices nor shows that prices are chaotic. |
| Optional holdout | The model is fitted once, on the closes before the holdout. It then forecasts each holdout close one step ahead, using the real closes up to the day before. The plot draws these forecasts. The separate forward forecast uses all supplied closes. |
| Previous close, Drift | Two naive guesses: the last close, and the last close plus the average daily change before the holdout. |
| MAE, RMSE | Two ways to average the size of the misses. RMSE punishes big misses more. |
| MAE ratio | ARIMA's MAE divided by the previous close's MAE. Below 1 means ARIMA missed by less; about 1 means it added nothing. |

Both simulated samples have built-in patterns: each day's change leans on the
day before, and there is a small upward drift. Their scores only check that the
script works. This is an educational experiment, not a trading system. A holdout
of 20 closes is a small sample, so its ratio is noisy and is not evidence of
forecasting skill. Try `--holdout 100` on real data.

## Tests

```sh
python -m unittest discover -s tests -v
```

This script replaces the separate [equity version](https://github.com/0xmrpinheiro/chaos-theory-equity-dynamics).
For a separate example of event
streaming rather than historical forecasting, see the [Crypto WebSocket Ingestion Pipeline](https://github.com/0xmrpinheiro/crypto-websocket-ingestion-pipeline).

Licensed under [GPL-3.0](LICENSE).