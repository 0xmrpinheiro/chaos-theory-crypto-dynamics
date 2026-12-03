"""Compare ARIMA with naive baselines on daily prices, next to a separate logistic-map demo."""

import argparse
import logging
import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA


OHLC = ["Open", "High", "Low", "Close"]
ARIMA_ORDER = (1, 1, 1)
MIN_MODEL_ROWS = 30
# An AR or MA term must stay between -1 and 1; a fit that ends this close to a limit is often poor.
NEAR_LIMIT = 0.98
DEFAULT_START = date(2020, 1, 1)
# Adjusted prices carry rounding noise, so a high can sit a hair below the close.
BOUND_TOLERANCE = 1e-6
ROW_LENGTH_HELP = "A CSV row has more values than the header; use commas only between columns."


def crypto_sample():
    """Generate deterministic daily OHLC bars, including weekends, for the offline demo."""
    rng = np.random.default_rng(73)
    shocks = rng.normal(size=180)
    volatility = np.where(np.arange(179) < 135, 0.009, 0.02)
    log_returns = volatility * (shocks[1:] + 0.45 * shocks[:-1]) + 0.0004
    close = 40_000 * np.exp(np.r_[0.0, np.cumsum(log_returns)])
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * (1 + rng.uniform(0.002, 0.008, len(close))),
            "Low": np.minimum(open_, close) * (1 - rng.uniform(0.002, 0.008, len(close))),
            "Close": close,
        },
        index=pd.date_range("2024-01-01", periods=len(close), freq="D", name="Date"),
    )


def equity_sample():
    """Generate deterministic weekday bars for the offline demo; these are not quotes for a ticker."""
    rng = np.random.default_rng(42)
    shocks = rng.normal(0, 0.55, 180)
    changes = shocks[1:] + 0.4 * shocks[:-1] + 0.06
    close = 100 + np.r_[0.0, np.cumsum(changes)]
    open_ = np.r_[100.0, close[:-1]] + rng.normal(0, 0.15, len(close))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + rng.uniform(0.1, 0.7, len(close)),
            "Low": np.minimum(open_, close) - rng.uniform(0.1, 0.7, len(close)),
            "Close": close,
        },
        index=pd.bdate_range("2024-01-02", periods=len(close), name="Date"),
    )


@dataclass(frozen=True)
class Asset:
    """What differs between the two markets; everything else is shared."""

    sample: Callable[[], pd.DataFrame]
    sample_label: str
    example_ticker: str
    bar_label: str
    auto_adjust: bool
    utc_days: bool  # Crypto days are UTC days; equity days are the dates as written.
    every_day: bool  # Crypto trades daily; equities skip weekends and holidays.
    decimals: int

    @property
    def day_suffix(self):
        return " UTC" if self.utc_days else ""

    def today(self):
        return datetime.now(timezone.utc).date() if self.utc_days else date.today()


ASSETS = {
    "crypto": Asset(
        sample=crypto_sample, sample_label="synthetic OHLC sample (not Bitcoin market data)",
        example_ticker="BTC-USD", bar_label="historical daily bars",
        auto_adjust=False, utc_days=True, every_day=True, decimals=2,
    ),
    "equity": Asset(
        sample=equity_sample, sample_label="synthetic OHLC sample (not market data)",
        example_ticker="AAPL", bar_label="adjusted daily bars",
        auto_adjust=True, utc_days=False, every_day=False, decimals=4,
    ),
}


def parse_days(index, asset):
    """Read ISO dates as one calendar day per bar, under the asset's rule for time zones."""
    written = pd.Index(index.astype(str)).str.replace(r"\s*UTC$", "", regex=True)
    if asset.utc_days:
        return pd.to_datetime(written, format="ISO8601", errors="coerce", utc=True).normalize().tz_localize(None)
    # Drop any UTC offset, which may differ from row to row.
    written = written.str.replace(r"^(\d{4}-\d\d-\d\d[T ].*?)(?:Z|[+-]\d\d(?::?\d\d)?)$", r"\1", regex=True)
    return pd.to_datetime(written, format="ISO8601", errors="coerce").normalize()


def name_days(days):
    """List up to five dates for an error message."""
    listed = ", ".join(f"{day:%Y-%m-%d}" for day in days[:5])
    return listed + (f" and {len(days) - 5} more" if len(days) > 5 else "")


def clean_history(frame, asset=ASSETS["crypto"]):
    """Validate and sort one daily series; don't fill gaps with invented prices."""
    if frame is None or frame.empty:
        raise ValueError("No price bars were returned.")
    if missing := set(OHLC) - set(frame.columns):
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")
    bars = frame.loc[:, OHLC].apply(pd.to_numeric, errors="coerce")
    dates = parse_days(bars.index, asset)
    if dates.isna().any():
        raise ValueError(f"Price bars must have valid, unique dates; could not read '{bars.index[dates.isna()][0]}'.")
    if dates.has_duplicates:
        raise ValueError("Price bars must have valid, unique dates; repeated: "
                         f"{name_days(dates[dates.duplicated()].unique())}.")
    bars.index = dates.rename("Date")
    bars = bars.sort_index()
    bad = ~(np.isfinite(bars) & (bars > 0)).all(axis=1)
    if bad.any():
        raise ValueError(f"OHLC prices must be positive and finite; check {name_days(bars.index[bad])}.")
    unbounded = (bars["High"] < bars[["Open", "Close", "Low"]].max(axis=1) * (1 - BOUND_TOLERANCE)) | (
        bars["Low"] > bars[["Open", "Close"]].min(axis=1) * (1 + BOUND_TOLERANCE)
    )
    if unbounded.any():
        raise ValueError("Each bar's high and low must bound its open and close; "
                         f"check {name_days(bars.index[unbounded])}.")
    if asset.every_day:
        missing = pd.date_range(bars.index[0], bars.index[-1], freq="D").difference(bars.index)
        if len(missing):
            raise ValueError("Expected consecutive daily bars, including weekends; "
                             f"missing: {name_days(missing)}. For stocks, use --asset equity.")
    return bars


def read_table(path):
    """Read a comma-separated file with every digit; a comma at the end of a row is allowed."""
    with warnings.catch_warnings(record=True, action="ignore") as extra_values:
        warnings.simplefilter("always", pd.errors.ParserWarning)
        try:
            table = pd.read_csv(path, index_col=False, float_precision="round_trip")
        except pd.errors.ParserError as error:
            raise ValueError(f"{ROW_LENGTH_HELP} ({' '.join(str(error).split())})") from error
    header = str(table.columns[0])
    for separator, name in [(";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")]:
        if len(table.columns) == 1 and separator in header:
            raise ValueError(f"The CSV separates its columns with {name}; use commas.")
    if extra_values:
        raise ValueError(ROW_LENGTH_HELP)
    return table


def read_prices(path):
    table = read_table(path)
    if "Date" not in table.columns:
        raise ValueError("Missing columns: Date.")
    return table.set_index("Date")


def drop_delisting_guess(record):
    """Yahoo's client says "possibly delisted" for any empty reply, including a network problem."""
    record.msg = str(record.msg).replace("possibly delisted; ", "")
    return True


def download_history(ticker, start, end, asset=ASSETS["crypto"]):
    from yfinance import download

    logging.getLogger("yfinance").addFilter(drop_delisting_guess)
    try:
        frame = download(
            ticker, start=start, end=end, interval="1d", auto_adjust=asset.auto_adjust,
            progress=False, threads=False, multi_level_index=False,
        )
    except Exception as error:
        raise ValueError(" ".join(f"The download failed: {type(error).__name__}: {error}".split())) from error
    if frame is None or frame.empty:
        raise ValueError(f"No data was returned for {ticker}. Check the ticker, the dates and your network connection.")
    return clean_history(frame, asset)


def generate_chaos(x0, r, n):
    """Generate a unitless logistic-map trajectory, independent of prices."""
    if n < 1 or not 0 < x0 < 1 or not 0 < r <= 4:
        raise ValueError("Use n >= 1, 0 < x0 < 1, and 0 < r <= 4.")
    values = np.empty(n)
    values[0] = x0
    for i in range(1, n):
        values[i] = r * values[i - 1] * (1 - values[i - 1])
    return values


def calculate_atr(bars, window=14):
    """Average the latest true ranges, without wrapping the last close to day one."""
    if window < 1 or len(bars) < window:
        raise ValueError("ATR needs a positive window and at least that many bars.")
    previous_close = bars["Close"].shift()
    ranges = pd.concat([
        bars["High"] - bars["Low"],
        (bars["High"] - previous_close).abs(),
        (bars["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    return float(ranges.iloc[-window:].mean())


def fit_arima(values, fitted_on):
    """Fit the model, and print one line when the fit looks unreliable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = ARIMA(values, order=ARIMA_ORDER).fit()
    problems = [] if fitted.mle_retvals["converged"] else ["did not converge"]
    for name, terms in [("AR", fitted.arparams), ("MA", fitted.maparams)]:
        problems += [f"has an {name} term of {term:.4f}, close to the limit of 1 or -1"
                     for term in terms if abs(term) >= NEAR_LIMIT]
    if problems:
        print(f"Warning: the ARIMA fit on {fitted_on} {' and '.join(problems)}; its forecasts may be poor.",
              file=sys.stderr)
    return fitted


def forecast_prices(close, steps=5):
    if len(close) < MIN_MODEL_ROWS or steps < 1:
        raise ValueError(f"ARIMA needs at least {MIN_MODEL_ROWS} closes and a positive horizon.")
    values = np.asarray(close, dtype=float)
    scale = values[-1]
    if np.all(values == scale):
        return np.full(steps, scale)
    # Fit on price levels in units of the last available close for numerical scaling.
    fitted = fit_arima(values / scale, "all closes")
    return np.asarray(fitted.forecast(steps=steps)) * scale


@dataclass(frozen=True)
class HoldoutResult:
    dates: pd.Index
    actual: np.ndarray
    arima: np.ndarray
    previous_close: np.ndarray
    drift: np.ndarray

    def errors(self):
        """Return (name, MAE, RMSE) for each method."""
        rows = []
        for name, predicted in [
            ("ARIMA", self.arima), ("Previous close", self.previous_close), ("Drift", self.drift),
        ]:
            miss = self.actual - predicted
            rows.append((name, float(np.abs(miss).mean()), float(np.sqrt(np.square(miss).mean()))))
        return rows

    def mae_ratio(self):
        """ARIMA's MAE over the previous close's MAE; NaN when the previous close is never wrong."""
        (_, arima, _), (_, previous, _), _ = self.errors()
        return arima / previous if previous else float("nan")


def evaluate_holdout(close, length):
    """Forecast each holdout close from the closes before it; nothing is refitted on the holdout."""
    if length < 1 or len(close) - length < MIN_MODEL_ROWS:
        raise ValueError(f"Leave at least {MIN_MODEL_ROWS} closes before the holdout.")
    values = np.asarray(close, dtype=float)
    train, actual = values[:-length], values[-length:]
    previous_close = values[-length - 1:-1]
    scale = train[-1]
    if np.all(train == scale):
        arima = previous_close.copy()
    else:
        fitted = fit_arima(train / scale, "the closes before the holdout")
        extended = fitted.append(actual / scale, refit=False)
        arima = np.asarray(extended.predict(start=len(train), end=len(values) - 1)) * scale
    return HoldoutResult(
        dates=close.index[-length:],
        actual=actual,
        arima=arima,
        previous_close=previous_close,
        drift=previous_close + np.diff(train).mean(),
    )


def build_figure(close, forecast, trajectory, perturbed, score=None):
    """Draw recent closes, the holdout if there is one, the forward forecast, and the logistic map."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    length = 0 if score is None else len(score.actual)
    recent = close.iloc[-max(45, length + 15):]
    days = np.arange(1 - len(recent), 1)
    figure, (price_ax, map_ax) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    price_ax.axvline(0, color="#777777", alpha=0.65, linewidth=1)
    if score is None:
        price_ax.plot(days, recent, color="#2554a4", label="Input closes")
    else:
        mae = {name: np.format_float_positional(value, precision=5, fractional=False, trim="-")
               for name, value, _ in score.errors()}
        split = len(recent) - length
        price_ax.plot(days[:split], recent.iloc[:split], color="#2554a4", label="Training closes")
        price_ax.plot(days[split - 1:], recent.iloc[split - 1:], color="#2554a4", marker="o", markersize=3,
                      label="Holdout closes")
        price_ax.plot(days[split:], score.previous_close, color="#6b6b6b", linestyle=":", marker="s", markersize=5,
                      markerfacecolor="none", label=f"Previous close (MAE {mae['Previous close']})")
        price_ax.plot(days[split:], score.arima, color="#b84d16", marker="^", markersize=3,
                      label=f"ARIMA one-step (MAE {mae['ARIMA']})")
        price_ax.axvline(days[split - 1], color="#777777", alpha=0.65, linewidth=1, linestyle="--")
        price_ax.annotate("training ends", (days[split - 1], 0.02), xycoords=("data", "axes fraction"),
                          xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color="#555555")
    price_ax.plot(np.arange(len(forecast) + 1), np.r_[recent.iloc[-1], forecast],
                  "o--", color="#b84d16", label="ARIMA forecast", markersize=4, markevery=slice(1, None))
    price_ax.set(title="ARIMA on daily closes", xlabel="Observation relative to last close", ylabel="Price")
    price_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=8, frameon=False)

    map_ax.plot(trajectory, color="#2554a4", label="x₀ = 0.41", alpha=0.85)
    map_ax.plot(perturbed, color="#b84d16", label="x₀ = 0.410001", alpha=0.75, linestyle="--")
    map_ax.set(title="Independent logistic map (r = 3.9)", xlabel="Iteration",
               ylabel="Unitless state", ylim=(0, 1.05))
    map_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=8, frameon=False)
    return figure


def save_plot(path, *args):
    from matplotlib import pyplot as plt

    figure = build_figure(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_path(text):
    """Return the file the plot will be written to; a name without a file type gets .png."""
    path = Path(text)
    if not text.strip() or text.endswith(("/", "\\")) or path.is_dir():
        raise argparse.ArgumentTypeError(f"'{text}' is not a file name; use a name such as chart.png.")
    has_type = os.path.splitext(path.name)[1].strip(".")
    return path if has_type else path.with_name(path.name.rstrip(".") + ".png")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=sorted(ASSETS), default="crypto",
                        help="Market rules: crypto trades every UTC day; equity skips weekends and holidays.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Use the offline sample (default).")
    source.add_argument("--csv", type=Path, help="Read Date, Open, High, Low, and Close columns.")
    source.add_argument("--ticker", help="Download historical daily bars for one ticker, such as BTC-USD or AAPL.")
    parser.add_argument("--start", type=date.fromisoformat, help=f"Used with --ticker (default {DEFAULT_START}).")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="Exclusive end date, used with --ticker (default today; UTC for crypto).")
    parser.add_argument("--steps", type=positive_int, default=5, help="Number of subsequent daily bars.")
    parser.add_argument("--atr-window", type=positive_int, default=14)
    parser.add_argument("--holdout", type=positive_int,
                        help="Score the last closes one step ahead against two naive baselines.")
    parser.add_argument("--plot", type=plot_path, help="Write a PNG visualization.")
    args = parser.parse_args(argv)
    if args.ticker is None and (args.start is not None or args.end is not None):
        parser.error("--start and --end only apply to --ticker.")
    asset = ASSETS[args.asset]

    try:
        if args.csv is not None:
            bars = clean_history(read_prices(args.csv), asset)
            label = f"CSV ({args.csv})"
        elif args.ticker is not None:
            ticker = args.ticker.strip().upper()
            if not ticker or any(c.isspace() or c == "," for c in ticker):
                raise ValueError(f"Supply a single ticker such as {asset.example_ticker}.")
            start, end = args.start or DEFAULT_START, args.end or asset.today()
            if start >= end:
                raise ValueError("--end must be after --start.")
            bars = download_history(ticker, start, end, asset)
            label = f"Yahoo Finance {asset.bar_label} ({ticker})"
        else:
            bars = asset.sample()
            label = asset.sample_label

        close = bars["Close"]
        atr = calculate_atr(bars, args.atr_window)
        score = evaluate_holdout(close, args.holdout) if args.holdout else None
        forecast = forecast_prices(close, args.steps)
        trajectory = generate_chaos(0.41, 3.9, 45)
        if args.plot:
            save_plot(args.plot, close, forecast, trajectory, generate_chaos(0.410001, 3.9, 45), score)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    places = asset.decimals
    print(f"Source: {label}")
    print(f"Bars: {len(bars)} ({bars.index[0]:%Y-%m-%d} to {bars.index[-1]:%Y-%m-%d}{asset.day_suffix})")
    print(f"Recent ATR ({args.atr_window} bars; simple mean): {atr:.{places}f} "
          f"({100 * atr / close.iloc[-1]:.2f}% of last close)")
    print(f"ARIMA{ARIMA_ORDER} forecast for {args.steps} daily observations after the last bar:")
    print("  " + ", ".join(f"{value:.{places}f}" for value in forecast))
    print("Independent logistic map (unitless, not a price forecast); first five values:")
    print("  " + ", ".join(f"{value:.4f}" for value in trajectory[:5]))
    if score is not None:
        print(f"One-step holdout: {score.dates[0]:%Y-%m-%d} to {score.dates[-1]:%Y-%m-%d} "
              f"({len(score.actual)} closes; model fitted once, before the holdout)")
        for name, mae, rmse in score.errors():
            print(f"  {name}: MAE={mae:.{places}f}, RMSE={rmse:.{places}f}")
        ratio = score.mae_ratio()
        if np.isnan(ratio):
            print("  MAE ratio, ARIMA / previous close: n/a (the previous close was never wrong)")
        else:
            print(f"  MAE ratio, ARIMA / previous close: {ratio:.3f} "
                  "(about 1.00 means no skill over repeating the last close)")
    if args.plot:
        print(f"Plot: {args.plot}")


if __name__ == "__main__":
    main()