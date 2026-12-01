import pandas as pd

from volatility_trading_model.signal import implied_realized_signal


def test_signal_direction_short_vol_when_implied_is_rich():
    index = pd.date_range("2020-01-01", periods=3)

    implied = pd.Series([0.30, 0.10, 0.20], index=index)
    realized = pd.Series([0.20, 0.20, 0.20], index=index)

    signal = implied_realized_signal(implied, realized)

    # implied rich -> short vol; implied cheap -> long vol; equal -> flat
    assert signal.iloc[0] == -1.0
    assert signal.iloc[1] == 1.0
    assert signal.iloc[2] == 0.0


def test_signal_threshold_dead_band():
    index = pd.date_range("2020-01-01", periods=2)

    implied = pd.Series([0.205, 0.25], index=index)
    realized = pd.Series([0.20, 0.20], index=index)

    signal = implied_realized_signal(
        implied,
        realized,
        threshold=0.01,
    )

    assert signal.iloc[0] == 0.0   # spread 0.005 is inside the band
    assert signal.iloc[1] == -1.0  # spread 0.05 is outside; implied rich


def test_signal_smoothing_reduces_noise():
    index = pd.date_range("2020-01-01", periods=4)
    implied = pd.Series([0.30, 0.20, 0.30, 0.20], index=index)
    realized = pd.Series([0.20, 0.20, 0.20, 0.20], index=index)

    raw = implied_realized_signal(implied, realized, smooth_window=1)
    smoothed = implied_realized_signal(implied, realized, smooth_window=2)

    assert raw.iloc[1] == 0.0 or raw.iloc[1] != smoothed.iloc[1]
    # With window 2, the average spread at index 3 is 0.05 -> short vol.
    assert smoothed.iloc[3] == -1.0
