import numpy as np
import pandas as pd

from btc_sidekick.vrp import btc_vol_model_comparison, short_variance_backtest, vrp_series


def _hourly(days=400, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24
    rets = rng.normal(0, 0.004, n)
    close = 30000 * np.exp(np.cumsum(rets))
    dates = pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": dates, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})


def test_vrp_series_and_backtest():
    ohlcv = _hourly()
    dvol = pd.DataFrame({
        "timestamp": ohlcv["timestamp"],
        "open": 55.0, "high": 56.0, "low": 54.0, "close": 55.0,
    })
    vrp = vrp_series(dvol, ohlcv)
    assert {"implied_var", "realized_var", "vrp"} <= set(vrp.columns)
    out = short_variance_backtest(vrp)
    assert out["days_in"] > 0
    assert np.isfinite(out["sharpe"])


def test_btc_vol_model_comparison_keys():
    results = btc_vol_model_comparison(_hourly(days=400, seed=1))
    assert {"har_qlike", "naive_qlike", "garch_loglik", "gjr_loglik", "egarch_loglik"} <= set(results)
    assert results["gjr_loglik"] >= results["garch_loglik"] - 5
