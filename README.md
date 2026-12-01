# Volatility Trading Model

A research-oriented Python project that:

- Downloads daily prices with the Alpaca Market Data API
- Computes close-to-close and Parkinson realized volatility
- Forecasts one-step-ahead volatility with a rolling GARCH(1,1) (via `arch`)
- Generates long/short volatility signals from implied versus expected realized volatility
- Runs a simplified variance-swap-style backtest with transaction costs
- Includes unit tests

## Disclaimer

This is educational research code. It is not trading advice and not production
derivatives infrastructure. The reported backtest performance is not evidence
of a tradable strategy.

The backtest does not model:

- Actual option prices or an implied-volatility surface
- Variance-swap strike, notional, or settlement conventions
- Volatility caps, convexity adjustments, or discounting
- Margin, collateral, or financing
- Bid-ask spreads beyond a flat turnover cost
- Liquidity limits or execution delay beyond a one-day signal lag
- Data errors beyond what the downloader returns

## Installation

Python 3.10 or later is recommended.

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Beyond GARCH(1,1)

`volatility_trading_model/har_garch_family.py` adds the models practitioners reach for after plain GARCH:

- **GJR-GARCH (Glosten-Jagannathan-Runkle, 1993)** and **EGARCH (Nelson, 1991)** with Student-t innovations — both capture the leverage effect that symmetric GARCH misses. The news-impact curve is exposed so the asymmetry is visible, not just fitted.
- **HAR-RV (Corsi, 2009)** — heterogeneous autoregression on daily/weekly/monthly realized variance, the standard benchmark that routinely beats GARCH on QLIKE.
- **QLIKE loss** for forecast evaluation (robust to noisy realized-variance proxies, unlike MSE).

## BTC sidekick (Deribit)

`btc_sidekick/vrp.py` measures the BTC volatility risk premium directly: DVOL (Deribit's 30-day implied vol index) squared minus trailing realized variance, then backtests a short-variance position that is only on when the premium is positive, net of costs. It also compares HAR-RV vs naive realized-variance forecasts (QLIKE) and GARCH/GJR/EGARCH log-likelihoods on BTC daily returns.
