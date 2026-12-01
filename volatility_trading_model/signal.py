from __future__ import annotations

import numpy as np
import pandas as pd


def implied_realized_signal(
    implied_volatility: pd.Series,
    realized_volatility: pd.Series,
    threshold: float = 0.0,
    smooth_window: int = 1,
) -> pd.Series:
    """
    Generate a long/short volatility signal from implied vs. realized vol.

    Let spread = implied_volatility - realized_volatility (both annualized
    decimal vol).

    +1 (long volatility):
        spread < -threshold. Options are priced below the volatility you
        expect to realize, so you buy variance and profit if realized
        variance exceeds implied variance.

    -1 (short volatility):
        spread > threshold. Options are priced above expected realized
        volatility, so you sell variance and collect the premium.

     0 (flat):
        |spread| <= threshold.

    `realized_volatility` should be an expectation of future volatility
    (for example a GARCH forecast), not backward-looking realized
    volatility, or the signal mixes in information the trader already
    has about the past.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if smooth_window < 1:
        raise ValueError("smooth_window must be positive")

    implied = pd.Series(implied_volatility, dtype=float)
    realized = pd.Series(realized_volatility, dtype=float)

    spread = implied - realized
    if smooth_window > 1:
        spread = spread.rolling(smooth_window).mean()

    signal = pd.Series(np.nan, index=spread.index, name="signal")
    signal.loc[spread < -threshold] = 1.0
    signal.loc[spread > threshold] = -1.0
    signal.loc[spread.abs() <= threshold] = 0.0

    return signal
