from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252.0


@dataclass
class BacktestResult:
    """Container for backtest output."""

    daily: pd.DataFrame
    summary: dict


def run_variance_swap_backtest(
    returns: pd.Series,
    signal: pd.Series,
    implied_volatility: pd.Series,
    transaction_cost_bps: float = 2.0,
    notional: float = 1.0,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> BacktestResult:
    """
    Run a simplified variance-swap-style backtest.

    The position for day t is the signal from day t-1 (one-day lag, so no
    look-ahead). Daily payoff per unit of position:

        realized_variance_t - implied_variance_t   (both daily units)

    where realized_variance_t = r_t^2 and implied_variance_t =
    (implied_vol_t)^2 / annualization. A long position (+1) receives
    realized minus implied, so it profits when realized variance exceeds
    implied variance. A short position (-1) is the reverse.

    Transaction costs:

        |position_t - position_{t-1}| * transaction_cost_bps / 10,000

    This is not a market-standard variance-swap valuation. It ignores
    strike and settlement conventions, variance notional scaling,
    discounting, margin, volatility caps, and the option replication
    that a real variance-swap payoff depends on.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative")
    if notional <= 0:
        raise ValueError("notional must be positive")

    frame = pd.concat(
        [
            pd.Series(returns, name="return", dtype=float),
            pd.Series(signal, name="signal", dtype=float),
            pd.Series(
                implied_volatility,
                name="implied_volatility",
                dtype=float,
            ),
        ],
        axis=1,
    ).sort_index()

    frame["realized_variance"] = frame["return"].pow(2)
    frame["implied_variance"] = (
        frame["implied_volatility"].pow(2) / annualization
    )
    frame["variance_edge_daily"] = (
        frame["realized_variance"] - frame["implied_variance"]
    )

    # Signal generated at close of t-1 is traded for day t.
    frame["position"] = frame["signal"].shift(1).fillna(0.0) * notional
    frame["position_change"] = (
        frame["position"].diff().abs().fillna(frame["position"].abs())
    )
    frame["transaction_cost"] = (
        frame["position_change"] * transaction_cost_bps / 10_000.0
    )

    frame["gross_pnl"] = frame["position"] * frame["variance_edge_daily"]
    frame["net_pnl"] = frame["gross_pnl"] - frame["transaction_cost"]

    daily = frame.dropna(
        subset=["return", "implied_volatility", "variance_edge_daily"]
    ).copy()
    daily["equity"] = daily["net_pnl"].cumsum()

    if daily.empty:
        summary = {
            "total_pnl": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "turnover": np.nan,
            "observations": 0,
        }
        return BacktestResult(daily=daily, summary=summary)

    pnl = daily["net_pnl"]
    drawdown = daily["equity"] - daily["equity"].cummax()

    pnl_std = pnl.std(ddof=1)
    annualized_volatility = pnl_std * np.sqrt(annualization)
    annualized_return = pnl.mean() * annualization
    sharpe = (
        pnl.mean() / pnl_std * np.sqrt(annualization)
        if pnl_std > 0
        else np.nan
    )

    summary = {
        "total_pnl": float(pnl.sum()),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_volatility),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": float(drawdown.min()),
        "turnover": float(daily["position_change"].sum()),
        "observations": int(len(daily)),
    }
    return BacktestResult(daily=daily, summary=summary)
