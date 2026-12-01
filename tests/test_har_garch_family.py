import numpy as np
import pytest

from volatility_trading_model.har_garch_family import (
    fit_garch_family,
    har_rv_forecast,
    news_impact_curve,
    qlike_loss,
)


def _simulate_gjr(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    omega, alpha, gamma, beta = 0.05, 0.05, 0.10, 0.85
    sigma2 = np.full(n, 1.0)
    eps = np.zeros(n)
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + gamma * eps[t - 1] ** 2 * (eps[t - 1] < 0) + beta * sigma2[t - 1]
        eps[t] = rng.normal(0, np.sqrt(sigma2[t]))
    return eps, sigma2


def test_gjr_beats_garch_on_asymmetric_data():
    eps, _ = _simulate_gjr()
    gjr = fit_garch_family(eps, model="GJR", dist="normal")
    garch = fit_garch_family(eps, model="GARCH", dist="normal")
    assert gjr["log_likelihood"] > garch["log_likelihood"]
    nic = news_impact_curve(gjr)
    assert nic[-3] > nic[3]


def test_egarch_fits():
    eps, _ = _simulate_gjr(seed=1)
    fit = fit_garch_family(eps, model="EGARCH", dist="t")
    assert np.isfinite(fit["log_likelihood"])


def test_har_rv_forecasts_positive_and_reasonable():
    _, sigma2 = _simulate_gjr(n=1200, seed=2)
    out = har_rv_forecast(sigma2, horizon=1, train_window=250)
    fc = out["forecast"].dropna()
    assert len(fc) > 100
    assert (fc > 0).all()
    assert out["coefficients"] is not None


def test_qlike_zero_for_perfect_forecast_and_penalises_error():
    rv = np.array([1.0, 2.0, 3.0, 4.0])
    assert qlike_loss(rv, rv) == pytest.approx(0.0, abs=1e-12)
    assert qlike_loss(rv, rv * 2) > 0
    assert qlike_loss(rv, rv * 0.5) > qlike_loss(rv, rv * 2)
