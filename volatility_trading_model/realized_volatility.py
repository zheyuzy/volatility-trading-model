from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252.0


def _validate_ohlc(data: pd.DataFrame) -> None:
    required = {"High", "Low"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing High/Low columns: {sorted(missing)}")


def close_to_close_volatility(
    close: pd.Series,
    window: int = 21,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """
    Rolling annualized close-to-close realized volatility.

    Uses log returns and the sample standard deviation (ddof=1) over
    `window` observations.
    """
    if window < 2:
        raise ValueError("window must be at least 2")

    close = pd.Series(close, dtype=float).replace([np.inf, -np.inf], np.nan)
    if (close <= 0).any():
        raise ValueError("Close prices must be positive")

    log_returns = np.log(close).diff()
    return log_returns.rolling(window).std(ddof=1) * np.sqrt(annualization)


def parkinson_volatility(
    data: pd.DataFrame,
    window: int = 21,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """
    Rolling annualized Parkinson (1980) high-low volatility estimator.

    Single-period variance estimate:

        [ln(High / Low)]^2 / (4 ln 2)

    The rolling variance is the mean of that quantity over `window`
    days, annualized and square-rooted. It ignores opening gaps and
    drift, so it is biased when those are material.
    """
    if window < 1:
        raise ValueError("window must be positive")

    _validate_ohlc(data)

    high = pd.Series(data["High"], dtype=float)
    low = pd.Series(data["Low"], dtype=float)

    if (high <= 0).any() or (low <= 0).any():
        raise ValueError("High and Low prices must be positive")

    daily_variance = np.log(high / low).pow(2) / (4.0 * np.log(2.0))
    return np.sqrt(daily_variance.rolling(window).mean() * annualization)


def realized_variance_from_returns(
    returns: pd.Series,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """
    Annualized single-day realized variance from daily returns.

    Each value is r_t^2 * annualization, i.e. the squared daily return
    scaled to annual units.
    """
    returns = pd.Series(returns, dtype=float)
    return returns.pow(2) * annualization
