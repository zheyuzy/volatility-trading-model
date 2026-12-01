import numpy as np
import pandas as pd

from volatility_trading_model.realized_volatility import (
    close_to_close_volatility,
    parkinson_volatility,
    realized_variance_from_returns,
)


def test_close_to_close_volatility_is_zero_for_constant_returns():
    returns = pd.Series([0.01] * 30)
    close = 100.0 * (1.0 + returns).cumprod()

    volatility = close_to_close_volatility(close, window=10)

    assert volatility.iloc[-1] < 1e-10


def test_close_to_close_volatility_matches_manual_calculation():
    close = pd.Series([100.0, 101.0, 99.0, 102.0, 101.0, 103.0])
    window = 3

    log_returns = np.log(close).diff()
    expected = log_returns.rolling(window).std(ddof=1).iloc[-1] * np.sqrt(252)

    actual = close_to_close_volatility(close, window=window).iloc[-1]

    assert np.isclose(actual, expected)


def test_parkinson_volatility_is_positive_for_nonzero_range():
    index = pd.date_range("2020-01-01", periods=10)
    data = pd.DataFrame(
        {
            "Open": [100.0] * 10,
            "High": [102.0] * 10,
            "Low": [98.0] * 10,
            "Close": [100.0] * 10,
        },
        index=index,
    )

    volatility = parkinson_volatility(data, window=5)

    assert volatility.dropna().ge(0).all()
    assert volatility.iloc[-1] > 0


def test_parkinson_rejects_nonpositive_prices():
    index = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame(
        {"High": [1.0, 0.0, 1.0], "Low": [0.5, 0.5, 0.5]}, index=index
    )

    try:
        parkinson_volatility(data, window=2)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for non-positive prices")


def test_realized_variance_from_returns_scales_squared_returns():
    returns = pd.Series([0.01, -0.02])

    variance = realized_variance_from_returns(returns, annualization=252.0)

    assert np.allclose(variance.values, [0.0001 * 252, 0.0004 * 252])
