# ARIMA vs. Naive Baselines on Daily Prices

**Can a standard forecasting model beat "tomorrow's price = today's price"?**
This small Python lesson fits an ARIMA(1,1,1) model to daily closing prices and
scores it against two simple guesses. It works for crypto and for stocks. A
**separate logistic map** shows how a tiny change at the start can grow large.
The map does not enter the price forecast.

> **The equity version moved here.** The old
> [chaos-theory-equity-dynamics](https://github.com/0xmrpinheiro/chaos-theory-equity-dynamics)
> repository is replaced by this one. Use `--asset equity` for stocks.

**Supported:** Python 3.11, 3.12, 3.13 and 3.14 on Linux, macOS and Windows. CI tests every one of these.

**Status: complete.** This lesson is finished. It still gets bug fixes and
dependency updates, but no new features are planned. If something is broken,
[open an issue](https://github.com/0xmrpinheiro/chaos-theory-crypto-dynamics/issues/new).

## What this is and is not

- **It is** a lesson about baselines. Before you trust a forecast, check it against
  simple guesses such as "tomorrow's price = today's price".
- **It is** a small script with tests. It runs offline on simulated prices, or on
  historical daily prices from Yahoo Finance or a CSV file.
- **It is not** a forecast to trade on. It gives no advice to buy or sell.
- **It is not** a model of prices made from chaos theory. The logistic map is only an
  illustration of how a tiny change at the start can grow large. It does not predict
  prices, and it does not show that prices are chaotic.
- **It is not** proof that ARIMA works or fails on real markets. A short holdout is noisy.

![Left: simulated daily closes with the last 20 closes held out, ARIMA one-step forecasts and the previous close. Right: two logistic-map trajectories](docs/crypto-demo.png)

The answer depends on how many closes you score. With the last 20 closes of the
simulated crypto example, ARIMA does slightly worse than repeating the last
close. This is the last part of the output:

```text
One-step holdout: 2024-06-09 to 2024-06-28 (20 closes; model fitted once, before the holdout)
  ARIMA: MAE=614.84, RMSE=738.06
  Previous close: MAE=575.69, RMSE=722.75
  Drift: MAE=571.57, RMSE=719.58
  MAE ratio, ARIMA / previous close: 1.068 (about 1.00 means no skill over repeating the last close)
```

### More closes, different winner

Below 1, ARIMA missed by less than repeating the last close. Above 1, it missed by more.
This table shows that ratio for both simulated samples:

| `--holdout` | 5 | 10 | 15 | 20 | 25 | 50 | 100 | 110 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crypto sample | 1.305 | 1.149 | 1.023 | 1.068 | 0.934 | 0.818 | 0.843 | 0.847 | 2.243 |
| Equity sample | 0.829 | 0.890 | 0.958 | 1.002 | 0.968 | 0.861 | 0.890 | 0.897 | 0.904 |

- **Crypto sample:** ARIMA lost at every length from 1 to 20 and won at every length from 23 to 114.
- **Equity sample:** ARIMA won at every length from 24 to 150. Below 24, it won at some lengths and lost at others.
- **Why ARIMA can win here:** the samples have a pattern built in. Real prices may not.
- **Why 2.243 is so bad:** that fit got stuck. Its MA term ended at 0.9996, next to its limit of 1.
  The script prints a warning line when this happens.

Measured on 3 December 2026 with Python 3.12 to 3.14, pandas 2.3.3 and statsmodels 0.15.0.

## Quick start

You need Git, internet access for the first install, and Python 3.11 to 3.14.
The commands below use Python 3.12. To use another supported version, change
`3.12` to that version. You do not need to activate the virtual environment:
each command calls its Python directly. After the install, the sample runs and
the tests work offline.

```sh
git clone https://github.com/0xmrpinheiro/chaos-theory-crypto-dynamics.git
cd chaos-theory-crypto-dynamics
```

**macOS / Linux**

On Debian or Ubuntu with the system Python, install `python3.12-venv` first.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python crypto_prediction.py --sample --holdout 20 --plot crypto-demo.png
.venv/bin/python crypto_prediction.py --asset equity --sample --holdout 20 --plot equity-demo.png
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe crypto_prediction.py --sample --holdout 20 --plot crypto-demo.png
.\.venv\Scripts\python.exe crypto_prediction.py --asset equity --sample --holdout 20 --plot equity-demo.png
```

The first run uses a simulated crypto price. The second uses a simulated stock.
Open `crypto-demo.png` and `equity-demo.png` to see the charts. Both the prices
and the logistic-map values in these examples are synthetic.

This is the full output of the crypto run with Python 3.12 on Linux:

```text
Source: synthetic OHLC sample (not Bitcoin market data)
Bars: 180 (2024-01-01 to 2024-06-28 UTC)
Recent ATR (14 bars; simple mean): 839.52 (2.45% of last close)
ARIMA(1, 1, 1) forecast for 5 daily observations after the last bar:
  34343.62, 34361.36, 34368.98, 34372.26, 34373.68
Independent logistic map (unitless, not a price forecast); first five values:
  0.4100, 0.9434, 0.2082, 0.6430, 0.8953
One-step holdout: 2024-06-09 to 2024-06-28 (20 closes; model fitted once, before the holdout)
  ARIMA: MAE=614.84, RMSE=738.06
  Previous close: MAE=575.69, RMSE=722.75
  Drift: MAE=571.57, RMSE=719.58
  MAE ratio, ARIMA / previous close: 1.068 (about 1.00 means no skill over repeating the last close)
Plot: crypto-demo.png
```

The last digits can differ a little on other systems. For example, Python 3.11
installs older NumPy and SciPy versions. There the crypto ARIMA MAE was 614.63,
and the equity run also printed `Warning: the ARIMA fit on all closes did not converge; its forecasts may be poor.`

## Run on historical daily bars

**macOS / Linux**

```sh
.venv/bin/python crypto_prediction.py --ticker BTC-USD --start 2020-01-01 --end 2025-01-01 --holdout 20
.venv/bin/python crypto_prediction.py --asset equity --ticker AAPL --start 2020-01-01 --end 2025-01-01 --holdout 20
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe crypto_prediction.py --ticker BTC-USD --start 2020-01-01 --end 2025-01-01 --holdout 20
.\.venv\Scripts\python.exe crypto_prediction.py --asset equity --ticker AAPL --start 2020-01-01 --end 2025-01-01 --holdout 20
```

To use your own file, replace `--ticker`, `--start` and `--end` with `--csv prices.csv`.

The ticker commands download **historical daily prices** from Yahoo Finance, not
a live stream. The end date is exclusive and defaults to today. `--asset` picks
the market rules:

| | `--asset crypto` (default) | `--asset equity` |
| --- | --- | --- |
| Days | Every UTC day; a missing day is an error | Weekends and holidays may be missing |
| Date of a bar | The UTC day | The date as written |
| Downloaded prices | Not adjusted | Adjusted for splits and dividends |

A CSV needs `Date`, `Open`, `High`, `Low`, and `Close` columns, ISO dates and one
bar per day. A date may also have a time and a time zone (`Z`, `UTC` or an offset such
as `+02:00`). Errors name the dates to fix. The script never fills gaps. With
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
| Warning line | The fit did not converge, or its AR or MA term is 0.98 or more (or -0.98 or less), close to the limit of 1 or -1. Its forecasts may be poor. |

Both simulated samples have built-in patterns: each day's change leans on the
day before, and there is a small upward drift. Their scores only check that the
script works. This is an educational experiment, not a trading system. A holdout
of 20 closes is a small sample, so its ratio is noisy and is not evidence of
forecasting skill. Try `--holdout 100` on real data.

## Tests

**macOS / Linux**

```sh
.venv/bin/python -m unittest discover -s tests -v
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

With pytest installed, a bare `pytest` also runs the same tests.

For a separate example of event
streaming rather than historical forecasting, see the [Crypto WebSocket Ingestion Pipeline](https://github.com/0xmrpinheiro/crypto-websocket-ingestion-pipeline).

Licensed under the [MIT license](LICENSE).