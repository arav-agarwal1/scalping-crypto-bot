"""Pure technical indicator functions. No state. Each takes a Series or DataFrame."""

import math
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


# ---------------------------------------------------------------------------
# Regime indicators (list[float] in, latest float out)
# ---------------------------------------------------------------------------


def calculate_adx(
    highs: List[float],
    lows: List[float],
    closes: List[float],
    period: int = 14,
) -> float:
    """Average Directional Index (Wilder) — measures trend strength.

    Computes directional movement (+DM, -DM) and true range, smooths each with
    Wilder's running-sum method, derives +DI and -DI, then
    DX = 100 * |+DI - -DI| / (+DI + -DI), and finally ADX as the Wilder running
    average of the DX series.  A high ADX (e.g. > 25) signals a strong trend; a
    low ADX (e.g. < 20) signals a range.

    Args:
        highs: Bar high prices, oldest to newest.
        lows: Bar low prices, oldest to newest.
        closes: Bar close prices, oldest to newest.
        period: Wilder smoothing window, default 14.

    Returns:
        The latest ADX value in [0, 100].  Returns 0.0 when there are fewer than
        2 * period + 1 bars (not enough data to seed the double smoothing) or the
        input lengths disagree.
    """
    bar_count = len(closes)
    enough_data = bar_count >= (2 * period + 1)
    if not enough_data:
        return 0.0

    lengths_match = len(highs) == bar_count and len(lows) == bar_count
    if not lengths_match:
        return 0.0

    high_arr = np.asarray(highs, dtype=float)
    low_arr = np.asarray(lows, dtype=float)
    close_arr = np.asarray(closes, dtype=float)

    plus_dm_list: List[float] = []
    minus_dm_list: List[float] = []
    true_range_list: List[float] = []
    for i in range(1, bar_count):
        up_move = float(high_arr[i] - high_arr[i - 1])
        down_move = float(low_arr[i - 1] - low_arr[i])

        plus_dm = 0.0
        plus_dm_dominant = up_move > down_move and up_move > 0.0
        if plus_dm_dominant:
            plus_dm = up_move
        plus_dm_list.append(plus_dm)

        minus_dm = 0.0
        minus_dm_dominant = down_move > up_move and down_move > 0.0
        if minus_dm_dominant:
            minus_dm = down_move
        minus_dm_list.append(minus_dm)

        high_low = float(high_arr[i] - low_arr[i])
        high_close = abs(float(high_arr[i] - close_arr[i - 1]))
        low_close = abs(float(low_arr[i] - close_arr[i - 1]))
        true_range = max(high_low, high_close, low_close)
        true_range_list.append(true_range)

    smoothed_tr = _wilder_smooth(true_range_list, period)
    smoothed_plus_dm = _wilder_smooth(plus_dm_list, period)
    smoothed_minus_dm = _wilder_smooth(minus_dm_list, period)

    dx_list = _directional_index_series(smoothed_tr, smoothed_plus_dm, smoothed_minus_dm)

    enough_dx = len(dx_list) >= period
    if not enough_dx:
        return 0.0

    adx_series = _wilder_average(dx_list, period)
    if len(adx_series) == 0:
        return 0.0
    return float(adx_series[-1])


def calculate_atr(
    highs: List[float],
    lows: List[float],
    closes: List[float],
    period: int = 14,
) -> float:
    """Average True Range (Wilder) — measures absolute volatility per bar.

    True range for a bar is the greatest of: high-low, |high - prev_close|, and
    |low - prev_close|.  ATR is the Wilder running average of the true ranges.
    Used both for position sizing and for the ATR-based hard stop.

    Args:
        highs: Bar high prices, oldest to newest.
        lows: Bar low prices, oldest to newest.
        closes: Bar close prices, oldest to newest.
        period: Wilder smoothing window, default 14.

    Returns:
        The latest ATR value in price units.  Returns 0.0 when there are fewer
        than period + 1 bars or the input lengths disagree.
    """
    bar_count = len(closes)
    enough_data = bar_count >= period + 1
    if not enough_data:
        return 0.0

    lengths_match = len(highs) == bar_count and len(lows) == bar_count
    if not lengths_match:
        return 0.0

    true_range_list: List[float] = []
    for i in range(1, bar_count):
        high_low = highs[i] - lows[i]
        high_close = abs(highs[i] - closes[i - 1])
        low_close = abs(lows[i] - closes[i - 1])
        true_range = max(high_low, high_close, low_close)
        true_range_list.append(true_range)

    atr_series = _wilder_average(true_range_list, period)
    if len(atr_series) == 0:
        return 0.0
    return float(atr_series[-1])


def calculate_hurst_exponent(prices: List[float], window: int = 128) -> float:
    """Hurst exponent via rescaled-range (R/S) analysis.

    Uses the last `window` prices' bar-to-bar changes.  For each scale n in a set
    of chunk sizes, the change series is split into non-overlapping chunks; for
    each chunk R/S is computed where R is the range of the cumulative deviations
    from the chunk mean and S is the chunk standard deviation, then averaged
    across chunks.  The Hurst exponent H is the least-squares slope of
    log(R/S) versus log(n).

    H < 0.5 indicates mean reversion, H = 0.5 a random walk, H > 0.5 a persistent
    (trending) series.

    Args:
        prices: Prices, oldest to newest.
        window: Number of most-recent prices to analyse, default 128.

    Returns:
        Estimated Hurst exponent.  Returns 0.5 (random walk) when there is too
        little data or the series is flat.
    """
    enough_data = len(prices) >= window
    if not enough_data:
        return 0.5

    series = np.asarray(prices[-window:], dtype=float)
    changes = np.diff(series)

    too_few_changes = len(changes) < 8
    if too_few_changes:
        return 0.5

    series_is_flat = float(np.std(changes)) == 0.0
    if series_is_flat:
        return 0.5

    chunk_sizes = _hurst_chunk_sizes(len(changes))
    too_few_scales = len(chunk_sizes) < 2
    if too_few_scales:
        return 0.5

    log_sizes: List[float] = []
    log_rescaled_ranges: List[float] = []
    for chunk_size in chunk_sizes:
        rs_value = _mean_rescaled_range(changes, chunk_size)
        rs_is_valid = rs_value > 0.0
        if rs_is_valid:
            log_sizes.append(math.log(chunk_size))
            log_rescaled_ranges.append(math.log(rs_value))

    enough_points = len(log_sizes) >= 2
    if not enough_points:
        return 0.5

    slope = _least_squares_slope(log_sizes, log_rescaled_ranges)
    return float(slope)


def calculate_bollinger_band_width(
    closes: List[float],
    period: int = 20,
    num_std: float = 2.0,
) -> float:
    """Bollinger band width as a fraction of the middle band.

    Formula: width = (upper - lower) / middle, where middle is the SMA of the
    last `period` closes and the bands are middle +/- num_std * std (population
    standard deviation).  A small width means the bands are squeezed (low
    volatility / range); a large width means expansion (often a trend or
    breakout).

    Args:
        closes: Close prices, oldest to newest.
        period: SMA / std window, default 20.
        num_std: Number of standard deviations for the bands, default 2.0.

    Returns:
        The latest band-width fraction.  Returns 0.0 when there are fewer than
        `period` closes or the middle band is zero.
    """
    enough_data = len(closes) >= period
    if not enough_data:
        return 0.0

    window = np.asarray(closes[-period:], dtype=float)
    middle_band = float(np.mean(window))
    band_std = float(np.std(window))

    middle_is_zero = middle_band == 0.0
    if middle_is_zero:
        return 0.0

    upper_band = middle_band + num_std * band_std
    lower_band = middle_band - num_std * band_std
    width = (upper_band - lower_band) / middle_band
    return float(width)


# ---------------------------------------------------------------------------
# Regime-indicator helpers
# ---------------------------------------------------------------------------


def _wilder_smooth(values: List[float], period: int) -> List[float]:
    """Wilder's running-sum smoothing used for +DM, -DM and true range.

    The first smoothed value is the sum of the first `period` raw values; each
    subsequent value is smoothed_t = smoothed_(t-1) - smoothed_(t-1)/period + value_t.

    Args:
        values: Raw per-bar values, oldest to newest.
        period: Smoothing window.

    Returns:
        Smoothed values, length len(values) - period + 1, or [] when too short.
    """
    enough = len(values) >= period
    if not enough:
        return []

    first_sum = 0.0
    for i in range(period):
        first_sum = first_sum + values[i]

    smoothed: List[float] = [first_sum]
    for i in range(period, len(values)):
        previous = smoothed[-1]
        next_value = previous - (previous / period) + values[i]
        smoothed.append(next_value)
    return smoothed


def _wilder_average(values: List[float], period: int) -> List[float]:
    """Wilder's running average (RMA), used to turn the DX series into ADX.

    The first value is the simple mean of the first `period` values; each
    subsequent value is (previous * (period - 1) + value_t) / period.

    Args:
        values: Raw per-bar values, oldest to newest.
        period: Smoothing window.

    Returns:
        Averaged values, length len(values) - period + 1, or [] when too short.
    """
    enough = len(values) >= period
    if not enough:
        return []

    first_sum = 0.0
    for i in range(period):
        first_sum = first_sum + values[i]
    first_average = first_sum / period

    averaged: List[float] = [first_average]
    for i in range(period, len(values)):
        previous = averaged[-1]
        next_value = (previous * (period - 1) + values[i]) / period
        averaged.append(next_value)
    return averaged


def _directional_index_series(
    smoothed_tr: List[float],
    smoothed_plus_dm: List[float],
    smoothed_minus_dm: List[float],
) -> List[float]:
    """Compute the DX series from Wilder-smoothed TR and directional movement.

    Args:
        smoothed_tr: Wilder-smoothed true range values.
        smoothed_plus_dm: Wilder-smoothed +DM values.
        smoothed_minus_dm: Wilder-smoothed -DM values.

    Returns:
        List of DX values aligned to the smoothed inputs.
    """
    dx_list: List[float] = []
    for i in range(len(smoothed_tr)):
        true_range_value = smoothed_tr[i]
        tr_is_zero = true_range_value == 0.0
        if tr_is_zero:
            dx_list.append(0.0)
            continue

        plus_di = 100.0 * (smoothed_plus_dm[i] / true_range_value)
        minus_di = 100.0 * (smoothed_minus_dm[i] / true_range_value)
        di_sum = plus_di + minus_di

        di_sum_is_zero = di_sum == 0.0
        if di_sum_is_zero:
            dx_list.append(0.0)
            continue

        dx = 100.0 * (abs(plus_di - minus_di) / di_sum)
        dx_list.append(dx)
    return dx_list


def _hurst_chunk_sizes(length: int) -> List[int]:
    """Return the doubling chunk sizes used for R/S analysis.

    Args:
        length: Number of points available in the change series.

    Returns:
        List of chunk sizes (8, 16, 32, ...) up to length // 2.
    """
    sizes: List[int] = []
    size = 8
    max_size = length // 2
    while size <= max_size:
        sizes.append(size)
        size = size * 2
    return sizes


def _mean_rescaled_range(changes: np.ndarray, chunk_size: int) -> float:
    """Average rescaled range (R/S) over non-overlapping chunks of one size.

    Args:
        changes: Array of bar-to-bar changes.
        chunk_size: Length of each non-overlapping chunk.

    Returns:
        Mean R/S across chunks, or 0.0 when no chunk yields a positive S.
    """
    total_points = len(changes)
    num_chunks = total_points // chunk_size
    if num_chunks == 0:
        return 0.0

    rs_values: List[float] = []
    for chunk_index in range(num_chunks):
        start = chunk_index * chunk_size
        end = start + chunk_size
        chunk = changes[start:end]
        chunk_mean = float(np.mean(chunk))
        deviations = chunk - chunk_mean
        cumulative = np.cumsum(deviations)
        range_value = float(np.max(cumulative) - np.min(cumulative))
        std_value = float(np.std(chunk))

        std_is_zero = std_value == 0.0
        if std_is_zero:
            continue
        rs_values.append(range_value / std_value)

    if len(rs_values) == 0:
        return 0.0
    return float(np.mean(rs_values))


def _least_squares_slope(xs: List[float], ys: List[float]) -> float:
    """Least-squares slope of ys versus xs.

    Args:
        xs: Independent values.
        ys: Dependent values, same length as xs.

    Returns:
        The fitted slope.  Returns 0.5 when xs has zero variance.
    """
    point_count = len(xs)
    mean_x = sum(xs) / point_count
    mean_y = sum(ys) / point_count

    numerator = 0.0
    denominator = 0.0
    for i in range(point_count):
        delta_x = xs[i] - mean_x
        delta_y = ys[i] - mean_y
        numerator = numerator + delta_x * delta_y
        denominator = denominator + delta_x * delta_x

    denominator_is_zero = denominator == 0.0
    if denominator_is_zero:
        return 0.5
    return numerator / denominator
