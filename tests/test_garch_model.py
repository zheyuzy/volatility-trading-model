import numpy as np
import pandas as pd

from volatility_trading_model.garch_model import forecast_garch_volatility


def test_garch_returns_series_with_original_index():
    rng = np.random.default_rng(42)
    index = pd.date_range("2020-01-01", periods=160)
    returns = pd.Series(rng.normal(0.0, 0.01, size=len(index)), index=index)

    forecast = forecast_garch_volatility(
        returns,
        window=100,
        min_observations=80,
    )

    assert forecast.index.equals(returns.index)
    assert forecast.name == "garch_vol"
    assert forecast.dropna().ge(0).all()
    assert forecast.notna().sum() > 0


def test_garch_forecast_is_roughly_annualized_sample_vol():
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=200)
    returns = pd.Series(rng.normal(0.0, 0.01, size=len(index)), index=index)

    forecast = forecast_garch_volatility(
        returns,
        window=150,
        min_observations=100,
    ).dropna()

    # True daily sigma is 1%, so annualized is about 0.159. Allow a wide
    # band; the test checks units and order of magnitude, not precision.
    assert 0.05 < forecast.median() < 0.40
