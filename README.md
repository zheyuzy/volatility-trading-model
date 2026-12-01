# Volatility Trading Model

A research-oriented Python project that:

- Downloads daily prices with `yfinance`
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
