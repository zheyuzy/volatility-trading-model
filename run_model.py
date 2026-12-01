from __future__ import annotations

import argparse

import pandas as pd

from volatility_trading_model.backtest import run_variance_swap_backtest
from volatility_trading_model.data import download_prices
from volatility_trading_model.garch_model import forecast_garch_volatility
from volatility_trading_model.realized_volatility import (
    close_to_close_volatility,
    parkinson_volatility,
)
from volatility_trading_model.signal import implied_realized_signal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a simple implied-vs-realized volatility model."
    )
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--garch-window", type=int, default=504)
    parser.add_argument("--realized-window", type=int, default=21)
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="Signal dead band in vol units (0.01 = 1 vol point).")
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=2.0)
    parser.add_argument(
        "--implied-vol-csv",
        default=None,
        help=(
            "Optional CSV with columns date,implied_volatility. Values must "
            "be annualized decimal vol (20%% = 0.20)."
        ),
    )
    parser.add_argument("--output", default="backtest_output.csv")
    return parser.parse_args()


def load_implied_volatility(
    index: pd.Index,
    csv_path: str | None,
    fallback: pd.Series,
) -> pd.Series:
    """
    Load external implied volatility, or build a clearly labeled demo proxy.

    The fallback is NOT option-implied volatility. It exists only so the
    project runs end to end without an options data vendor, and results
    built on it should not be interpreted as market evidence.
    """
    if csv_path is not None:
        implied = pd.read_csv(csv_path, parse_dates=["date"])
        missing = {"date", "implied_volatility"}.difference(implied.columns)
        if missing:
            raise ValueError(
                f"Implied-volatility CSV missing columns: {sorted(missing)}"
            )
        series = implied.set_index("date")["implied_volatility"].sort_index()
        return series.reindex(index).ffill()

    print(
        "WARNING: using synthetic implied volatility (1.20 x GARCH forecast). "
        "Supply --implied-vol-csv for real research."
    )
    return fallback * 1.20


def main() -> None:
    args = parse_args()

    prices = download_prices(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
    )

    close = prices["Adj Close"] if "Adj Close" in prices else prices["Close"]
    returns = close.pct_change().rename("return")

    realized_close = close_to_close_volatility(
        close, window=args.realized_window
    ).rename("realized_close_volatility")

    realized_parkinson = parkinson_volatility(
        prices, window=args.realized_window
    ).rename("realized_parkinson_volatility")

    garch_volatility = forecast_garch_volatility(
        returns, window=args.garch_window
    )

    implied_volatility = load_implied_volatility(
        index=prices.index,
        csv_path=args.implied_vol_csv,
        fallback=garch_volatility,
    ).rename("implied_volatility")

    signal = implied_realized_signal(
        implied_volatility=implied_volatility,
        realized_volatility=garch_volatility,
        threshold=args.threshold,
        smooth_window=args.smooth_window,
    )

    result = run_variance_swap_backtest(
        returns=returns,
        signal=signal,
        implied_volatility=implied_volatility,
        transaction_cost_bps=args.cost_bps,
    )

    output = result.daily.copy()
    output["realized_close_volatility"] = realized_close
    output["realized_parkinson_volatility"] = realized_parkinson
    output["garch_volatility"] = garch_volatility
    output["signal"] = signal
    output.to_csv(args.output, index_label="date")

    print(f"Ticker: {args.ticker}")
    print(f"Rows: {len(output)}")
    print(f"Saved: {args.output}")
    print("\nSummary:")
    for key, value in result.summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
