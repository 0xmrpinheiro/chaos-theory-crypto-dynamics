import logging
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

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
)


ROOT = Path(__file__).resolve().parents[1]
EQUITY = ASSETS["equity"]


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
        bars.index = ["2024-01-02T00:00:00+09:00", "2024-01-02T00:00:00-05:00"]
        self.assertEqual(clean_history(bars).index.strftime("%d").tolist(), ["01", "02"])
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
        outside = bars.copy()
        outside.loc[day, "Open"] = outside.loc[day, "High"] * 2
        ambiguous = bars.copy()
        ambiguous.index = ["03/04/2024", *bars.index[1:].strftime("%Y-%m-%d")]
        for message, frame in [
            ("missing: 2024-01-06", bars.drop(day)),
            ("repeated: 2024-01-06", pd.concat([bars, bars.loc[[day]]])),
            ("positive and finite; check 2024-01-06", negative),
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
                self.assertAlmostEqual(result.mae_ratio(), ratio, delta=0.02)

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
        from matplotlib import pyplot as plt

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
            result = self.run_cli("--sample", "--holdout", "20", "--plot", str(path))
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("synthetic OHLC sample (not Bitcoin market data)", result)
        self.assertIn("ARIMA(1, 1, 1) forecast", result)
        self.assertIn("Independent logistic map (unitless, not a price forecast)", result)
        self.assertIn("Previous close: MAE=", result)
        self.assertIn("Drift: MAE=", result)
        self.assertRegex(result, r"MAE ratio, ARIMA / previous close: 1\.0\d\d \(about 1\.00 means no skill")
        self.assertNotIn("Trading Instruction", result)

    def test_equity_demo_uses_the_equity_preset(self):
        result = self.run_cli("--asset", "equity", "--sample", "--holdout", "20")
        self.assertIn("synthetic OHLC sample (not market data)", result)
        self.assertIn("Bars: 180 (2024-01-02 to 2024-09-09)", result)
        self.assertIn("One-step holdout: 2024-08-13 to 2024-09-09", result)
        self.assertIn("MAE ratio", result)

    def test_equity_csv_accepts_weekday_bars(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            equity_sample().to_csv(path)
            result = self.run_cli("--asset", "equity", "--csv", str(path), "--holdout", "20")
            rejected = self.start_cli("--csv", str(path))
        self.assertIn("One-step holdout: 2024-08-13 to 2024-09-09", result)
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("For stocks, use --asset equity", rejected.stderr)

    def test_cli_rejects_options_it_would_otherwise_ignore(self):
        for arguments, message in [
            (["--ticker="], "Supply a single ticker such as BTC-USD"),
            (["--asset", "equity", "--ticker="], "Supply a single ticker such as AAPL"),
            (["--start", "2021-01-01"], "only apply to --ticker"),
            (["--sample", "--start", "2021-01-01"], "only apply to --ticker"),
            (["--csv", "prices.csv", "--end", "2021-01-01"], "only apply to --ticker"),
        ]:
            with self.subTest(arguments):
                result = self.start_cli(*arguments)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)

    def test_csv_uses_the_supplied_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            crypto_sample().to_csv(path)
            result = self.run_cli("--csv", str(path), "--holdout", "20")
        self.assertIn("Source: CSV", result)
        self.assertIn("One-step holdout: 2024-06-09 to 2024-06-28", result)

    def run_cli(self, *arguments):
        result = self.start_cli(*arguments)
        result.check_returncode()
        return result.stdout

    def start_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(ROOT / "crypto_prediction.py"), *arguments], cwd=ROOT,
            capture_output=True, text=True, timeout=60,
        )