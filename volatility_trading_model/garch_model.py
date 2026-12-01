from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model


TRADING_DAYS_PER_YEAR = 252.0


def forecast_garch_volatility(
    returns: pd.Series,
    window: int = 504,
    annualization: float = TRADING_DAYS_PER_YEAR,
    min_observations: int = 126,
) -> pd.Series:
    """
    Produce one-step-ahead rolling GARCH(1,1) volatility forecasts.

    For each date t, a constant-mean GARCH(1,1) model is fitted on the
    `window` returns ending at t-1, and the forecast for day t is
    annualized. No information from day t or later is used.

    Parameters
    ----------
    returns:
        Daily decimal returns, e.g. 0.01 for 1%.
    window:
        Number of observations used in each rolling fit.
    annualization:
        Trading days per year.
    min_observations:
        Minimum sample size needed before fitting; must not exceed window.

    Returns
    -------
    pandas.Series
        Annualized one-step-ahead volatility forecast (decimal, e.g. 0.18),
        indexed like the non-missing returns. Failed fits are NaN rather
        than being silently replaced.

    Notes
    -----
    Returns are multiplied by 100 for numerical stability, since `arch`
    models are typically fitted to percentage returns. The forecast is
    converted back to decimal volatility.
    """
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    if window < min_observations:
        raise ValueError("window must be >= min_observations")

    returns = pd.Series(returns, dtype=float).replace(
        [np.inf, -np.inf], np.nan
    )
    clean_returns = returns.dropna()

    forecasts = pd.Series(
        index=clean_returns.index,
        dtype=float,
        name="garch_vol",
    )

    for position in range(window, len(clean_returns)):
        sample = clean_returns.iloc[position - window : position]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = arch_model(
                    sample * 100.0,
                    mean="Constant",
                    vol="GARCH",
                    p=1,
                    o=0,
                    q=1,
                    dist="normal",
                    rescale=False,
                )
                result = model.fit(
                    disp="off",
                    show_warning=False,
                    options={"maxiter": 500},
                )
                variance = result.forecast(
                    horizon=1,
                    reindex=False,
                ).variance.iloc[-1, 0]

            # variance is in (percent)^2 units; convert to decimal daily vol,
            # then annualize.
            daily_vol = np.sqrt(max(float(variance), 0.0)) / 100.0
            forecasts.loc[clean_returns.index[position]] = (
                daily_vol * np.sqrt(annualization)
            )

        except Exception:
            # Leave NaN so that failed fits are visible and are not
            # replaced by an arbitrary value. Count them in production.
            forecasts.loc[clean_returns.index[position]] = np.nan

    return forecasts.reindex(returns.index)
