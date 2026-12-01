from __future__ import annotations

import numpy as np
import pandas as pd

from volatility_trading_model.har_garch_family import fit_garch_family, har_rv_forecast, qlike_loss


def vrp_series(dvol: pd.DataFrame, ohlcv: pd.DataFrame, window=30):
    df = ohlcv.sort_values("timestamp").reset_index(drop=True).copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    daily_rv = df.groupby("date")["log_return"].apply(lambda r: float((r.dropna() ** 2).sum() * 365))
    realized = daily_rv.rolling(window).mean().rename("realized_var")
    d = dvol.copy()
    d["date"] = pd.to_datetime(d["timestamp"]).dt.normalize()
    implied = (d.groupby("date")["close"].last() / 100.0) ** 2
    implied = implied.rename("implied_var")
    out = pd.concat([implied, realized], axis=1).dropna()
    out["vrp"] = out["implied_var"] - out["realized_var"]
    return out


def short_variance_backtest(vrp: pd.DataFrame, cost_bps=20.0, threshold=0.0):
    df = vrp.copy()
    position = (df["vrp"].shift(1) > threshold).astype(float)
    payoff = position * df["vrp"]
    turnover = position.diff().abs().fillna(0)
    net = payoff - turnover * cost_bps / 10000.0
    sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(365)) if net.std(ddof=1) > 0 else float("nan")
    return {"net_pnl": net, "sharpe": sharpe, "hit_rate": float((payoff > 0).mean()), "days_in": int(position.sum())}


def btc_vol_model_comparison(ohlcv: pd.DataFrame):
    df = ohlcv.sort_values("timestamp").reset_index(drop=True).copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    daily_rv = df.groupby("date")["log_return"].apply(lambda r: float((r.dropna() ** 2).sum()))
    har = har_rv_forecast(daily_rv.values, horizon=1, train_window=200)["forecast"]
    actual = pd.Series(daily_rv.values)
    frame = pd.DataFrame({"actual": actual, "har": pd.Series(har), "naive": actual.shift(1)}).dropna()
    results = {
        "har_qlike": qlike_loss(frame["actual"].values, frame["har"].values),
        "naive_qlike": qlike_loss(frame["actual"].values, frame["naive"].values),
    }
    daily_returns_pct = df.groupby("date")["log_return"].sum().values * 100
    for model in ("GARCH", "GJR", "EGARCH"):
        fit = fit_garch_family(daily_returns_pct, model=model, dist="t")
        results[f"{model.lower()}_loglik"] = fit["log_likelihood"]
    return results
