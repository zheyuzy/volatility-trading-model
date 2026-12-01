from __future__ import annotations

import pandas as pd

from .alpaca_client import get_bars

_TIMEFRAMES = {"1d": "1Day", "1h": "1Hour", "1m": "1Min"}


def download_prices(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    timeframe = _TIMEFRAMES.get(interval, interval)
    raw = get_bars(ticker, start, end, timeframe=timeframe, adjustment="raw")
    if raw.empty:
        raise ValueError(f"No data returned for ticker={ticker!r}")
    adj = get_bars(ticker, start, end, timeframe=timeframe, adjustment="all")
    data = raw.set_index("timestamp")[["open", "high", "low", "close", "volume"]].copy()
    data["adj_close"] = adj.set_index("timestamp")["close"]
    data["adj_close"] = data["adj_close"].fillna(data["close"])
    data.columns = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
    data.index = pd.to_datetime(data.index).tz_localize(None)
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    return data.dropna(subset=["Open", "High", "Low", "Close"])
