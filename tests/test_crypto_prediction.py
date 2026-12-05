import logging
import os
import subprocess
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

# One thread is faster for such small models. This must be set before NumPy loads.
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from crypto_prediction import (
    ASSETS,
    build_figure,
    calculate_atr,
    clean_history,
    crypto_sample,
    download_history,
    equity_sample,
    evaluate_holdout,
    forecast_prices,
    generate_chaos,
    main,
    read_prices,
)


ROOT = Path(__file__).resolve().parents[1]
EQUITY = ASSETS["equity"]


class FakeArima:
    """Stand in for the model with round numbers, so that printed results can be checked exactly."""

    def __init__(self, values, order):
        self.values = np.asarray(values)
        self.mle_retvals, self.arparams, self.maparams = {"converged": True}, [0.1], [0.1]

    def fit(self):
        return self

    def forecast(self, steps):
        return self.values[-1] * (1 + 0.01 * np.arange(1, steps + 1))

    def append(self, values, refit):
        return FakeArima(np.r_[self.values, values], None)

    def predict(self, start, end):
        return 1.01 * self.values[start - 1:end]


def simple_bars():
    """Closes rise by 1 for 30 days, and then are 132, 130 and 127."""
    close = np.r_[np.arange(100.0, 130.0), 132, 130, 127]
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close},
                        index=pd.date_range("2024-01-01", periods=33, name="Date"))


def run_main(*arguments):
    """Return the exit code, standard output and standard error of the command."""
    out, err, code = StringIO(), StringIO(), 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            main(list(arguments))
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


def run_csv(bars, *arguments):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "prices.csv"
        bars.to_csv(path)
        return run_main("--csv", str(path), *arguments)


class PriceBaselineTests(TestCase):
    def test_atr_uses_latest_bars_and_captures_both_gaps(self):
        bars = pd.DataFrame({"High": [11, 12, 25, 11], "Low": [9, 10, 20, 8], "Close": [10, 11, 24, 9]})
        self.assertAlmostEqual(calculate_atr(bars, 2), 15)
        self.assertAlmostEqual(calculate_atr(bars, 4), 8.5)
        self.assertAlmostEqual(calculate_atr(bars.iloc[:1], 1), 2)
        with self.assertRaises(ValueError):
            calculate_atr(bars, 5)

    def test_validates_daily_sequence_including_weekends(self):
        bars = crypto_sample().iloc[:10]
        cleaned = clean_history(bars.iloc[::-1])
        pd.testing.assert_frame_equal(cleaned, bars, check_freq=False)
        self.assertIn(pd.Timestamp("2024-01-06"), cleaned.index)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            clean_history(bars.drop("2024-01-06"))
        with self.assertRaisesRegex(ValueError, "unique dates"):
            clean_history(pd.concat([bars, bars.iloc[:1]]))

    def test_equity_bars_may_skip_weekends_and_holidays(self):
        bars = equity_sample().iloc[:10]
        pd.testing.assert_frame_equal(clean_history(bars.iloc[::-1], EQUITY), bars, check_freq=False)
        without_holiday = bars.drop("2024-01-04")
        pd.testing.assert_frame_equal(clean_history(without_holiday, EQUITY), without_holiday, check_freq=False)
        with self.assertRaisesRegex(ValueError, "missing: 2024-01-06, 2024-01-07.*--asset equity"):
            clean_history(bars)

    def test_equity_days_are_kept_as_written_and_crypto_days_are_utc(self):
        bars = equity_sample().iloc[:2]
        bars.index = ["2024-01-02T00:00:00+09:00", "2024-01-03T00:00:00-05:00"]
        self.assertEqual(clean_history(bars, EQUITY).index.strftime("%d").tolist(), ["02", "03"])
        bars.index = ["2024-01-02T00:00:00Z", "2024-01-03"]
        pd.testing.assert_index_equal(
            clean_history(bars, EQUITY).index, pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"))
        bars.index = ["2024-01-02T00:00:00+09:00", "2024-01-02T00:00:00-05:00"]
        self.assertEqual(clean_history(bars).index.strftime("%d").tolist(), ["01", "02"])
        for written in (["2024-01-02 00:00:00 UTC", "2024-01-03 23:59 UTC"], ["2024-01-02 UTC", "2024-01-03 UTC"]):
            bars.index = written
            for asset in ASSETS.values():
                self.assertEqual(clean_history(bars, asset).index.strftime("%d").tolist(), ["02", "03"])
        zoned = equity_sample().iloc[:2].tz_localize("Asia/Tokyo")
        self.assertEqual(clean_history(zoned, EQUITY).index.strftime("%d").tolist(), ["02", "03"])

    def test_high_and_low_may_be_off_by_rounding_but_not_more(self):
        for name, asset in ASSETS.items():
            bars = asset.sample().iloc[:10]
            top = bars[["Open", "Close"]].max(axis=1)
            bottom = bars[["Open", "Close"]].min(axis=1)
            with self.subTest(name):
                rounded = bars.assign(High=top * (1 - 1e-9), Low=bottom * (1 + 1e-9))
                pd.testing.assert_frame_equal(clean_history(rounded, asset), rounded, check_freq=False)
                for wrong in (bars.assign(High=top * (1 - 1e-5)), bars.assign(Low=bottom * (1 + 1e-5))):
                    with self.assertRaisesRegex(ValueError, "must bound its open and close; check 2024-01-0"):
                        clean_history(wrong, asset)

    def test_validation_errors_name_the_dates(self):
        bars = crypto_sample().iloc[:10]
        day = pd.Timestamp("2024-01-06")
        negative = bars.copy()
        negative.loc[day, "Low"] = -1
        zero = bars.copy()
        zero.loc[day, "Low"] = 0
        outside = bars.copy()
        outside.loc[day, "Open"] = outside.loc[day, "High"] * 2
        ambiguous = bars.copy()
        ambiguous.index = ["03/04/2024", *bars.index[1:].strftime("%Y-%m-%d")]
        for message, frame in [
            ("missing: 2024-01-06", bars.drop(day)),
            ("repeated: 2024-01-06", pd.concat([bars, bars.loc[[day]]])),
            ("positive and finite; check 2024-01-06", negative),
            ("positive and finite; check 2024-01-06", zero),
            ("bound its open and close; check 2024-01-06", outside),
            ("could not read '03/04/2024'", ambiguous),
        ]:
            for asset in ASSETS.values():
                if asset is EQUITY and message.startswith("missing"):
                    continue
                with self.subTest(message, asset=asset.example_ticker), self.assertRaisesRegex(ValueError, message):
                    clean_history(frame, asset)
        many_gaps = crypto_sample().iloc[[0, 8]]
        with self.assertRaisesRegex(ValueError, "2024-01-02, .*2024-01-06 and 2 more"):
            clean_history(many_gaps)

    def test_historical_download_uses_daily_single_ticker_prices(self):
        bars = crypto_sample()
        start, end = date(2024, 1, 1), date(2024, 6, 29)
        with patch("yfinance.download", return_value=bars) as download:
            downloaded = download_history("BTC-USD", start, end)
        pd.testing.assert_frame_equal(downloaded, bars, check_freq=False)
        download.assert_called_once_with(
            "BTC-USD", start=start, end=end, interval="1d", auto_adjust=False,
            progress=False, threads=False, multi_level_index=False,
        )

    def test_equity_download_asks_for_adjusted_prices(self):
        bars = equity_sample()
        with patch("yfinance.download", return_value=bars) as download:
            downloaded = download_history("AAPL", date(2024, 1, 2), date(2024, 10, 1), EQUITY)
        pd.testing.assert_frame_equal(downloaded, bars, check_freq=False)
        self.assertTrue(download.call_args.kwargs["auto_adjust"])

    def test_empty_download_mentions_the_network_and_not_a_delisting(self):
        def empty_reply(*args, **kwargs):
            logging.getLogger("yfinance").error("$BTC-USD: possibly delisted; no price data found")
            return pd.DataFrame()

        with self.assertLogs("yfinance") as logs, patch("yfinance.download", side_effect=empty_reply):
            with self.assertRaisesRegex(ValueError, "No data was returned for BTC-USD.*network connection"):
                download_history("BTC-USD", date(2024, 1, 1), date(2024, 6, 29))
        self.assertIn("no price data found", logs.output[0])
        self.assertNotIn("delisted", logs.output[0])

    def test_forward_forecast_values_are_pinned(self):
        expected = {
            "crypto": [34343.617, 34361.356, 34368.985, 34372.265, 34373.675],
            "equity": [102.74499, 102.76876, 102.77424, 102.77550, 102.77579],
        }
        for name, values in expected.items():
            with self.subTest(name):
                np.testing.assert_allclose(forecast_prices(ASSETS[name].sample()["Close"], 5), values, rtol=5e-4)

    def test_one_step_forecast_values_are_pinned(self):
        expected = {
            "crypto": ([37004.793, 37383.774, 38676.765], 34624.002, 1.0680),
            "equity": ([101.73282, 101.06449, 100.59221], 102.43235, 1.0025),
        }
        for name, (first, last, ratio) in expected.items():
            with self.subTest(name):
                result = evaluate_holdout(ASSETS[name].sample()["Close"], 20)
                np.testing.assert_allclose(result.arima[:3], first, rtol=5e-4)
                np.testing.assert_allclose(result.arima[-1], last, rtol=5e-4)
                self.assertAlmostEqual(result.mae_ratio(), ratio, delta=0.002)

    def test_holdout_baselines_use_only_earlier_closes(self):
        for name, asset in ASSETS.items():
            bars = asset.sample()
            close = bars["Close"]
            with self.subTest(name):
                result = evaluate_holdout(close, 20)
                pd.testing.assert_index_equal(result.dates, close.index[-20:])
                np.testing.assert_array_equal(result.actual, close.iloc[-20:])
                np.testing.assert_array_equal(result.previous_close, close.shift(1).iloc[-20:])
                mean_step = (close.iloc[-21] - close.iloc[0]) / (len(close) - 21)
                np.testing.assert_allclose(result.drift, close.shift(1).iloc[-20:] + mean_step)
                self.assertLess(np.abs(result.arima - result.previous_close).max(), 3 * calculate_atr(bars))

    def test_one_step_forecasts_cannot_see_the_close_they_predict(self):
        close = crypto_sample()["Close"]
        original = evaluate_holdout(close, 20)
        for k in (0, 1, 10, 19):
            changed = close.copy()
            changed.iloc[-20 + k:] *= 1.5
            result = evaluate_holdout(changed, 20)
            for field in ("arima", "previous_close", "drift"):
                with self.subTest(position=k, field=field):
                    np.testing.assert_allclose(getattr(result, field)[:k + 1], getattr(original, field)[:k + 1])
                    if k < 19:
                        self.assertNotAlmostEqual(getattr(result, field)[k + 1], getattr(original, field)[k + 1])

    def test_holdout_scales_with_the_price_unit(self):
        for name, asset in ASSETS.items():
            close = asset.sample()["Close"]
            with self.subTest(name):
                np.testing.assert_allclose(
                    evaluate_holdout(close * 1000, 20).arima, evaluate_holdout(close, 20).arima * 1000, rtol=5e-4)

    def test_flat_training_closes_fall_back_to_the_previous_close(self):
        close = pd.Series(np.r_[np.full(40, 42.0), 43.0, 41.0], index=pd.date_range("2024-01-01", periods=42))
        result = evaluate_holdout(close, 2)
        np.testing.assert_array_equal(result.arima, [42.0, 43.0])
        self.assertEqual(result.mae_ratio(), 1)
        self.assertTrue(np.isnan(evaluate_holdout(close.iloc[:40], 2).mae_ratio()))

    def test_holdout_leaves_enough_training_closes(self):
        with self.assertRaisesRegex(ValueError, "at least 30 closes before"):
            evaluate_holdout(crypto_sample()["Close"], 151)

    def test_flat_series_returns_flat_forecast(self):
        np.testing.assert_array_equal(forecast_prices(np.full(100, 42.0)), np.full(5, 42.0))

    def test_logistic_map_uses_only_its_own_state(self):
        x = generate_chaos(0.41, 3.9, 45)
        y = generate_chaos(0.410001, 3.9, 45)
        np.testing.assert_allclose(x[1:], 3.9 * x[:-1] * (1 - x[:-1]))
        self.assertGreater(np.max(np.abs(x - y)), 0.02)

    def test_figure_draws_the_holdout_only_when_there_is_one(self):
        close = crypto_sample()["Close"]
        curves = (close, forecast_prices(close), generate_chaos(0.41, 3.9, 45), generate_chaos(0.410001, 3.9, 45))
        for length in (None, 20, 100):
            score = evaluate_holdout(close, length) if length else None
            figure = build_figure(*curves, score)
            lines = {line.get_label().split(" (")[0]: line for line in figure.axes[0].lines
                     if not line.get_label().startswith("_")}
            with self.subTest(length=length):
                if score is None:
                    self.assertEqual(set(lines), {"Input closes", "ARIMA forecast"})
                else:
                    self.assertEqual(set(lines), {
                        "Training closes", "Holdout closes", "Previous close", "ARIMA one-step", "ARIMA forecast"})
                    np.testing.assert_array_equal(lines["Holdout closes"].get_ydata()[1:], score.actual)
                    np.testing.assert_array_equal(lines["ARIMA one-step"].get_ydata(), score.arima)
                    np.testing.assert_array_equal(lines["ARIMA one-step"].get_xdata(), np.arange(1 - length, 1))
            plt.close(figure)

    def test_offline_demo_writes_plot_and_labels_independent_outputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "crypto-demo.png"
            result = subprocess.run(
                [sys.executable, str(ROOT / "crypto_prediction.py"), "--sample", "--holdout", "20", "--plot", str(path)],
                cwd=ROOT, capture_output=True, text=True, timeout=60, check=True,
            ).stdout
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("synthetic OHLC sample (not Bitcoin market data)", result)
        self.assertIn("ARIMA(1, 1, 1) forecast", result)
        self.assertIn("Independent logistic map (unitless, not a price forecast)", result)
        self.assertIn("Previous close: MAE=", result)
        self.assertIn("Drift: MAE=", result)
        self.assertRegex(result, r"MAE ratio, ARIMA / previous close: 1\.0\d\d \(about 1\.00 means no skill")
        self.assertNotIn("Trading Instruction", result)

    def test_equity_demo_uses_the_equity_preset(self):
        code, result, _ = run_main("--asset", "equity", "--sample", "--holdout", "20")
        self.assertEqual(code, 0)
        self.assertIn("synthetic OHLC sample (not market data)", result)
        self.assertIn("Bars: 180 (2024-01-02 to 2024-09-09)", result)
        self.assertIn("One-step holdout: 2024-08-13 to 2024-09-09", result)
        self.assertIn("MAE ratio", result)

    def test_equity_csv_accepts_weekday_bars(self):
        code, result, _ = run_csv(equity_sample(), "--asset", "equity", "--holdout", "20")
        self.assertEqual(code, 0)
        self.assertIn("One-step holdout: 2024-08-13 to 2024-09-09", result)
        code, _, err = run_csv(equity_sample())
        self.assertEqual(code, 2)
        self.assertIn("For stocks, use --asset equity", err)

    def test_cli_rejects_options_it_would_otherwise_ignore(self):
        for arguments, message in [
            (["--ticker="], "Supply a single ticker such as BTC-USD"),
            (["--asset", "equity", "--ticker="], "Supply a single ticker such as AAPL"),
            (["--ticker", "BTC-USD", "--start", "2021-01-01", "--end", "2021-01-01"], "--end must be after --start"),
            (["--ticker", "BTC-USD", "--start", "2021-01-02", "--end", "2021-01-01"], "--end must be after --start"),
            (["--start", "2021-01-01"], "only apply to --ticker"),
            (["--sample", "--start", "2021-01-01"], "only apply to --ticker"),
            (["--csv", "prices.csv", "--end", "2021-01-01"], "only apply to --ticker"),
        ]:
            with self.subTest(arguments):
                code, _, err = run_main(*arguments)
                self.assertEqual(code, 2)
                self.assertIn(message, err)

    def test_csv_uses_the_supplied_input(self):
        code, result, _ = run_csv(crypto_sample(), "--holdout", "20")
        self.assertEqual(code, 0)
        self.assertIn("Source: CSV", result)
        self.assertIn("One-step holdout: 2024-06-09 to 2024-06-28", result)

    def test_ticker_options_reach_the_download(self):
        for name, adjusted in [("crypto", False), ("equity", True)]:
            asset = ASSETS[name]
            for options, start, end in [
                ([], date(2020, 1, 1), asset.today()),
                (["--start", "2023-05-06"], date(2023, 5, 6), asset.today()),
                (["--end", "2023-05-06"], date(2020, 1, 1), date(2023, 5, 6)),
            ]:
                with self.subTest(name, options=options), patch("crypto_prediction.ARIMA", FakeArima), \
                        patch("yfinance.download", return_value=asset.sample()) as download:
                    code, result, _ = run_main("--asset", name, "--ticker", " aapl ", *options)
                    self.assertEqual(code, 0)
                    download.assert_called_once_with(
                        "AAPL", start=start, end=end, interval="1d", auto_adjust=adjusted,
                        progress=False, threads=False, multi_level_index=False,
                    )
                    self.assertIn(f"Source: Yahoo Finance {asset.bar_label} (AAPL)\n", result)


@patch("crypto_prediction.ARIMA", FakeArima)
class ExactOutputTests(TestCase):
    """With FakeArima, every number below can be worked out by hand from simple_bars()."""

    def test_options_print_these_exact_numbers(self):
        for name, suffix, lines in [
            ("crypto", " UTC", [
                "Recent ATR (4 bars; simple mean): 3.25 (2.56% of last close)",
                "ARIMA(1, 1, 1) forecast for 2 daily observations after the last bar:",
                "  128.27, 129.54",
                "Independent logistic map (unitless, not a price forecast); first five values:",
                "  0.4100, 0.9434, 0.2082, 0.6430, 0.8953",
                "One-step holdout: 2024-01-31 to 2024-02-02 (3 closes; model fitted once, before the holdout)",
                "  ARIMA: MAE=3.11, RMSE=3.29",
                "  Previous close: MAE=2.67, RMSE=2.71",
                "  Drift: MAE=3.00, RMSE=3.11",
            ]),
            ("equity", "", [
                "Recent ATR (4 bars; simple mean): 3.2500 (2.56% of last close)",
                "ARIMA(1, 1, 1) forecast for 2 daily observations after the last bar:",
                "  128.2700, 129.5400",
                "Independent logistic map (unitless, not a price forecast); first five values:",
                "  0.4100, 0.9434, 0.2082, 0.6430, 0.8953",
                "One-step holdout: 2024-01-31 to 2024-02-02 (3 closes; model fitted once, before the holdout)",
                "  ARIMA: MAE=3.1100, RMSE=3.2882",
                "  Previous close: MAE=2.6667, RMSE=2.7080",
                "  Drift: MAE=3.0000, RMSE=3.1091",
            ]),
        ]:
            with self.subTest(name):
                code, out, err = run_csv(
                    simple_bars(), "--asset", name, "--steps", "2", "--atr-window", "4", "--holdout", "3")
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(out.splitlines()[1:], [
                    f"Bars: 33 (2024-01-01 to 2024-02-02{suffix})", *lines,
                    "  MAE ratio, ARIMA / previous close: 1.166 (about 1.00 means no skill over repeating the last close)",
                ])

    def test_flat_closes_have_no_ratio(self):
        no_ratio = "  MAE ratio, ARIMA / previous close: n/a (the previous close was never wrong)\n"
        code, out, _ = run_csv(simple_bars().assign(Open=42, High=42, Low=42, Close=42), "--holdout", "3")
        self.assertEqual(code, 0)
        self.assertIn("  42.00, 42.00, 42.00, 42.00, 42.00\n", out)
        self.assertIn(no_ratio, out)
        # Only the last closes are flat, so ARIMA is wrong and the previous close is not.
        bars = simple_bars()
        bars.iloc[-3:] = bars.iloc[-4]
        _, out, _ = run_csv(bars, "--holdout", "3")
        self.assertIn("  ARIMA: MAE=1.29, RMSE=1.29\n  Previous close: MAE=0.00, RMSE=0.00\n", out)
        self.assertIn(no_ratio, out)

    def draw(self, *arguments):
        """Return the figure that main() drew, with the labelled lines of its left chart."""
        with TemporaryDirectory() as directory, patch("matplotlib.pyplot.close"):
            path = Path(directory) / "new" / "chart.png"
            code, out, err = run_csv(simple_bars(), *arguments, "--plot", str(path))
            self.assertEqual((code, err), (0, ""))
            self.assertIn(f"Plot: {path}\n", out)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        figure = plt.gcf()
        self.addCleanup(plt.close, figure)
        return figure, {line.get_label(): line for line in figure.axes[0].lines}

    def test_chart_shows_each_series_where_it_belongs(self):
        figure, lines = self.draw("--steps", "2", "--holdout", "3")
        for label, days, values in [
            ("Training closes", range(-32, -2), range(100, 130)),
            ("Holdout closes", [-3, -2, -1, 0], [129, 132, 130, 127]),
            ("Previous close (MAE 2.6667)", [-2, -1, 0], [129, 132, 130]),
            ("ARIMA one-step (MAE 3.11)", [-2, -1, 0], [130.29, 133.32, 131.3]),
            ("ARIMA forecast", [0, 1, 2], [127, 128.27, 129.54]),
        ]:
            with self.subTest(label):
                np.testing.assert_array_equal(lines[label].get_xdata(), days)
                np.testing.assert_allclose(lines[label].get_ydata(), values)
        vertical = [line.get_xdata()[0] for line in figure.axes[0].lines if line.get_label().startswith("_")]
        self.assertEqual(vertical, [0, -3])
        self.assertEqual([(text.get_text(), text.xy[0]) for text in figure.axes[0].texts], [("training ends", -3)])
        # The two logistic maps, from their own starting points.
        first, second = (line.get_ydata() for line in figure.axes[1].lines)
        np.testing.assert_allclose(first, generate_chaos(0.41, 3.9, 45))
        np.testing.assert_allclose(second, generate_chaos(0.410001, 3.9, 45))

    def test_a_holdout_of_one_close_shows_every_series(self):
        _, lines = self.draw("--holdout", "1")
        for label in ("Holdout closes", "Previous close (MAE 3)", "ARIMA one-step (MAE 4.3)"):
            with self.subTest(label):
                self.assertNotIn(lines[label].get_marker(), ("None", "", " ", None))
        # The forecast marks only forecasts, so its line does not cover the points of the last close.
        self.assertEqual(lines["ARIMA forecast"].get_markevery(), slice(1, None))

    def test_plots_never_open_a_window(self):
        matplotlib.use("svg")
        self.draw()
        self.assertEqual(matplotlib.get_backend().lower(), "agg")


class CsvFormatTests(TestCase):
    def read(self, text):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            path.write_text(text)
            return read_prices(path)

    def test_saved_prices_reload_with_every_digit(self):
        for name, asset in ASSETS.items():
            with self.subTest(name):
                bars = asset.sample()
                reloaded = clean_history(self.read(bars.to_csv()), asset)
                pd.testing.assert_frame_equal(reloaded, bars, check_exact=True, check_freq=False)

    def test_a_comma_at_the_end_of_each_row_does_not_shift_columns(self):
        bars = simple_bars()
        header, *rows = bars.to_csv(lineterminator="\n").splitlines()
        reloaded = clean_history(self.read("\n".join([header, *(row + "," for row in rows)])))
        pd.testing.assert_frame_equal(reloaded, bars, check_freq=False)

    def test_an_extra_value_is_an_error_and_not_dropped(self):
        for rows in ("2024-01-01,1,2,1,1,234.5", "2024-01-01,1,2,1,1\n2024-01-02,1,2,1,1,234.5"):
            with self.subTest(rows), self.assertRaisesRegex(ValueError, "more values than the header"):
                self.read(f"Date,Open,High,Low,Close\n{rows}\n")

    def test_another_separator_is_named(self):
        for separator, name in [(";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")]:
            for close in ("1.5", "1,5"):
                with self.subTest(name, close=close), self.assertRaisesRegex(ValueError, f"columns with {name}"):
                    self.read(separator.join(["Date", "Close"]) + f"\n2024-01-01{separator}{close}\n")


class FitWarningTests(TestCase):
    def run_with_fit(self, converged=True, ar=0.1, ma=0.1):
        class Fit(FakeArima):
            def fit(self):
                self.mle_retvals, self.arparams, self.maparams = {"converged": converged}, [ar], [ma]
                if not converged:
                    warnings.warn("Maximum Likelihood optimization failed to converge.", ConvergenceWarning)
                return self

        with patch("crypto_prediction.ARIMA", Fit), warnings.catch_warnings():
            warnings.simplefilter("always")
            code, _, err = run_csv(simple_bars())
        self.assertEqual(code, 0)
        return err

    def test_an_unreliable_fit_prints_one_clear_line(self):
        for fit, problem in [
            ({"converged": False}, "did not converge"),
            ({"ma": 0.98}, "has an MA term of 0.9800, close to the limit of 1 or -1"),
            ({"ar": -0.9996}, "has an AR term of -0.9996, close to the limit of 1 or -1"),
            ({"converged": False, "ma": -1.0},
             "did not converge and has an MA term of -1.0000, close to the limit of 1 or -1"),
        ]:
            with self.subTest(fit):
                self.assertEqual(
                    self.run_with_fit(**fit), f"Warning: the ARIMA fit on all closes {problem}; its forecasts may be poor.\n")
        self.assertEqual(self.run_with_fit(ar=-0.979, ma=0.979), "")

    def test_the_sample_shows_the_warning_when_its_fit_is_stuck(self):
        code, out, err = run_main("--sample", "--holdout", "135")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"MAE ratio, ARIMA / previous close: 2\.")
        # On some systems the fit on all closes gives a second warning, and the MA term
        # rounds to 1.0000 (seen on Windows with Python 3.11).
        self.assertRegex(
            err, r"^Warning: the ARIMA fit on the closes before the holdout .*MA term of (0\.99|1\.0000)")
        self.assertNotIn("before the holdout", run_main("--sample", "--holdout", "20")[2])


class DownloadTests(TestCase):
    def test_unexpected_download_problems_are_one_line_errors(self):
        levels = crypto_sample()
        levels.columns = pd.MultiIndex.from_product([levels.columns, ["BTC-USD"]])
        for reply, message in [
            ({"side_effect": RuntimeError("rate\nlimited")}, "The download failed: RuntimeError: rate limited"),
            ({"return_value": levels}, "Missing columns: Close, High, Low, Open"),
        ]:
            with self.subTest(message), patch("yfinance.download", **reply):
                code, out, err = run_main("--ticker", "BTC-USD")
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err.splitlines()[-1])


@patch("crypto_prediction.ARIMA", FakeArima)
class PlotPathTests(TestCase):
    def test_the_printed_plot_path_is_the_file_that_was_written(self):
        with TemporaryDirectory() as directory:
            code, out, _ = run_main("--sample", "--plot", f"{directory}/noext")
            self.assertEqual(code, 0)
            self.assertIn(f"Plot: {Path(directory, 'noext.png')}\n", out)
            self.assertEqual([path.name for path in Path(directory).iterdir()], ["noext.png"])
            for name, written in [("dot.", "dot.png"), ("a.b.png", "a.b.png"), (".png", ".png.png")]:
                with self.subTest(name), patch("crypto_prediction.save_plot") as save_plot:
                    _, out, _ = run_main("--sample", "--plot", f"{directory}/{name}")
                    self.assertEqual(save_plot.call_args.args[0], Path(directory, written))
                    self.assertIn(f"Plot: {Path(directory, written)}\n", out)

    def test_a_folder_or_an_empty_plot_path_is_rejected(self):
        with TemporaryDirectory() as directory:
            for text in ("", " ", directory, f"{directory}/new/"):
                with self.subTest(text):
                    code, out, err = run_main("--sample", "--plot", text)
                    self.assertEqual((code, out), (2, ""))
                    self.assertIn("is not a file name", err)
            self.assertEqual(list(Path(directory).iterdir()), [])
