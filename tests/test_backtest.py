import numpy as np
import pandas as pd

from volatility_trading_model.backtest import run_variance_swap_backtest


def test_backtest_lags_signal_and_charges_costs():
    index = pd.date_range("2020-01-01", periods=4)

    returns = pd.Series([0.01, 0.02, -0.01, 0.00], index=index)
    signal = pd.Series([1.0, -1.0, 1.0, 0.0], index=index)
    implied = pd.Series([0.20] * 4, index=index)

    result = run_variance_swap_backtest(
        returns=returns,
        signal=signal,
        implied_volatility=implied,
        transaction_cost_bps=10.0,
    )
    daily = result.daily

    # First day has zero position because the signal is lagged.
    assert daily.loc[index[0], "position"] == 0.0
    # Second day trades the first day's signal.
    assert daily.loc[index[1], "position"] == 1.0
    assert daily["transaction_cost"].ge(0).all()
    assert np.isfinite(result.summary["total_pnl"])


def test_long_vol_profits_when_realized_exceeds_implied():
    index = pd.date_range("2020-01-01", periods=3)

    # Day 0 signal = +1 (long vol). Day 1 return is large, so realized
    # variance far exceeds implied variance; the long position should earn.
    returns = pd.Series([0.0, 0.05, 0.0], index=index)
    signal = pd.Series([1.0, 1.0, 1.0], index=index)
    implied = pd.Series([0.10, 0.10, 0.10], index=index)

    result = run_variance_swap_backtest(
        returns=returns,
        signal=signal,
        implied_volatility=implied,
        transaction_cost_bps=0.0,
    )

    assert result.daily.loc[index[1], "net_pnl"] > 0


def test_short_vol_profits_when_realized_below_implied():
    index = pd.date_range("2020-01-01", periods=3)

    returns = pd.Series([0.0, 0.0, 0.0], index=index)
    signal = pd.Series([-1.0, -1.0, -1.0], index=index)
    implied = pd.Series([0.20, 0.20, 0.20], index=index)

    result = run_variance_swap_backtest(
        returns=returns,
        signal=signal,
        implied_volatility=implied,
        transaction_cost_bps=0.0,
    )

    assert result.daily.loc[index[1], "net_pnl"] > 0
