from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_prices(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance.

    Parameters
    ----------
    ticker:
        Yahoo Finance symbol, such as "SPY".
    start, end:
        ISO-formatted date strings (end is exclusive in yfinance).
    interval:
        yfinance interval, usually "1d" for this project.

    Returns
    -------
    pandas.DataFrame
        Indexed by date with Open, High, Low, Close, Adj Close, and Volume
        where available.
    """
    data = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data is None or data.empty:
        raise ValueError(f"No data returned for ticker={ticker!r}")

    # Recent yfinance versions may return MultiIndex columns, e.g.
    # ("Close", "SPY"). Keep only the price field name.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            column[0] if isinstance(column, tuple) else column
            for column in data.columns
        ]

    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    return data.dropna(subset=["Open", "High", "Low", "Close"])
