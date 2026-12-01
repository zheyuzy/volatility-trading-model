from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model


def har_rv_forecast(rv, horizon=1, train_window=250):
    rv = pd.Series(np.asarray(rv, dtype=float))
    daily = rv
    weekly = rv.rolling(5).mean()
    monthly = rv.rolling(22).mean()
    target = rv.shift(-horizon)
    X = pd.DataFrame({"const": 1.0, "d": daily, "w": weekly, "m": monthly})
    forecasts = pd.Series(np.nan, index=rv.index, dtype=float)
    coefs = None
    for end in range(train_window, len(rv) - horizon):
        train = X.iloc[end - train_window:end].dropna()
        y = target.iloc[train.index]
        beta, *_ = np.linalg.lstsq(train.values, y.values, rcond=None)
        coefs = beta
        forecasts.iloc[end + horizon] = float(X.iloc[end].values @ beta)
    return {"forecast": forecasts, "coefficients": coefs}


def qlike_loss(realized_var, forecast_var):
    rv = np.asarray(realized_var, dtype=float)
    fv = np.asarray(forecast_var, dtype=float)
    mask = np.isfinite(rv) & np.isfinite(fv) & (fv > 0) & (rv > 0)
    ratio = rv[mask] / fv[mask]
    return float(np.mean(ratio - np.log(ratio) - 1))


def fit_garch_family(returns_pct, model="GJR", dist="t"):
    if model == "GJR":
        am = arch_model(returns_pct, mean="Zero", vol="Garch", p=1, o=1, q=1, dist=dist)
    elif model == "EGARCH":
        am = arch_model(returns_pct, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist=dist)
    elif model == "GARCH":
        am = arch_model(returns_pct, mean="Zero", vol="Garch", p=1, q=1, dist=dist)
    else:
        raise ValueError("model must be GARCH, GJR or EGARCH")
    result = am.fit(disp="off")
    return {
        "result": result,
        "log_likelihood": float(result.loglikelihood),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "conditional_volatility": result.conditional_volatility,
    }


def news_impact_curve(fit, shocks=(-3, -2, -1, 0, 1, 2, 3)):
    result = fit["result"]
    params = result.params
    omega = params.get("omega", 0.0)
    alpha = params.get("alpha[1]", 0.0)
    gamma = params.get("gamma[1]", 0.0)
    beta = params.get("beta[1]", 0.0)
    sigma2 = float(np.asarray(result.conditional_volatility)[-1] ** 2)
    out = {}
    for s in shocks:
        var = omega + alpha * s**2 + gamma * s**2 * (1 if s < 0 else 0) + beta * sigma2
        out[s] = float(np.sqrt(max(var, 0)))
    return out
