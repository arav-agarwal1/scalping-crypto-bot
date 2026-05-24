"""Pure technical indicator functions. No state. Each takes a Series or DataFrame."""

from typing import List
from typing import Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta


def ema(prices: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    Formula: EMA_t = price_t * k + EMA_(t-1) * (1 - k), where k = 2 / (period + 1).

    Args:
        prices: Series of close prices.
        period: Lookback window.

    Returns:
        Series of EMA values, same index as prices.
    """
    result = ta.ema(prices, length=period)
    if result is None:
        result = pd.Series(np.nan, index=prices.index)
    return result


def rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Relative strength index using Wilder's smoothing.

    Formula: RSI = 100 - (100 / (1 + RS)), where RS = avg_gain / avg_loss.
    When avg_gain == 0 and avg_loss == 0 (flat series), returns 50.0 (neutral).

    Args:
        prices: Series of close prices.
        period: Lookback window, default 14.

    Returns:
        Series of RSI values (0–100), same index as prices.
    """
    delta = prices.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = gains.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(com=period - 1, min_periods=period, adjust=False).mean()

    rsi_values = []
    for i in range(len(avg_gain)):
        gain_val = avg_gain.iloc[i]
        loss_val = avg_loss.iloc[i]
        if np.isnan(gain_val) or np.isnan(loss_val):
            rsi_values.append(np.nan)
        elif loss_val == 0.0 and gain_val == 0.0:
            rsi_values.append(50.0)
        elif loss_val == 0.0:
            rsi_values.append(100.0)
        else:
            rs = gain_val / loss_val
            rsi_val = 100.0 - (100.0 / (1.0 + rs))
            rsi_values.append(rsi_val)

    result = pd.Series(rsi_values, index=prices.index)
    return result


def volume_zscore(volumes: pd.Series, period: int = 20) -> float:
    """Z-score of the latest volume bar relative to the trailing window.

    Formula: z = (latest_volume - mean(window)) / std(window).
    Returns 0.0 if standard deviation is zero to avoid division by zero.

    Args:
        volumes: Series of volume values.
        period: Lookback window for mean and std, default 20.

    Returns:
        Float z-score of the most recent volume bar.
    """
    if len(volumes) < period:
        return 0.0

    window = volumes.iloc[-period:]
    latest_volume = float(volumes.iloc[-1])
    window_mean = float(window.mean())
    window_std = float(window.std())

    std_is_zero = window_std == 0.0
    if std_is_zero:
        return 0.0

    z = (latest_volume - window_mean) / window_std
    return float(z)


def bollinger_position(prices: pd.Series, period: int = 20, num_std: float = 2.0) -> float:
    """Position of the latest price within the Bollinger Band (0.0 = lower, 1.0 = upper).

    Formula: position = (price - lower_band) / (upper_band - lower_band).
    Clipped to [0.0, 1.0]. Returns 0.5 if band width is zero.

    Args:
        prices: Series of close prices.
        period: SMA window for the middle band, default 20.
        num_std: Number of standard deviations for the bands, default 2.

    Returns:
        Float in [0.0, 1.0] representing where price sits in the band.
    """
    if len(prices) < period:
        return 0.5

    window = prices.iloc[-period:]
    middle_band = float(window.mean())
    band_std = float(window.std())
    upper_band = middle_band + num_std * band_std
    lower_band = middle_band - num_std * band_std

    band_width = upper_band - lower_band
    band_is_flat = band_width == 0.0
    if band_is_flat:
        return 0.5

    latest_price = float(prices.iloc[-1])
    raw_position = (latest_price - lower_band) / band_width
    clipped_position = max(0.0, min(1.0, raw_position))
    return float(clipped_position)


def orderbook_imbalance(
    bids: List[Tuple[float, float]],
    asks: List[Tuple[float, float]],
    depth: int = 5,
) -> float:
    """Ratio of bid size to total size in the top N levels of the order book.

    Formula: imbalance = sum(bid_sizes[:depth]) / (sum(bid_sizes[:depth]) + sum(ask_sizes[:depth])).
    Returns 0.5 if both sides are empty.

    Args:
        bids: List of (price, size) tuples, sorted best-to-worst (highest price first).
        asks: List of (price, size) tuples, sorted best-to-worst (lowest price first).
        depth: Number of levels to include from each side, default 5.

    Returns:
        Float in [0.0, 1.0]. Above 0.5 means more buying pressure.
    """
    top_bids = bids[:depth]
    top_asks = asks[:depth]

    bid_size_total = 0.0
    for price, size in top_bids:
        bid_size_total = bid_size_total + size

    ask_size_total = 0.0
    for price, size in top_asks:
        ask_size_total = ask_size_total + size

    total_size = bid_size_total + ask_size_total
    total_is_zero = total_size == 0.0
    if total_is_zero:
        return 0.5

    imbalance = bid_size_total / total_size
    return float(imbalance)
