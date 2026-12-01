"""Volatility trading model package."""

from .data import download_prices
from .realized_volatility import (
    close_to_close_volatility,
    parkinson_volatility,
    realized_variance_from_returns,
)
from .garch_model import forecast_garch_volatility
from .signal import implied_realized_signal
from .backtest import BacktestResult, run_variance_swap_backtest

__all__ = [
    "download_prices",
    "close_to_close_volatility",
    "parkinson_volatility",
    "realized_variance_from_returns",
    "forecast_garch_volatility",
    "implied_realized_signal",
    "BacktestResult",
    "run_variance_swap_backtest",
]
