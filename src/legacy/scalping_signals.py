"""
Scalping signal logic — RETIRED 2026-05-24.

This module was the original entry/exit signal coordinator for the high-frequency
scalping strategy.  It was retired because the strategy is structurally unprofitable
at Coinbase tier-0 fees (1% round-trip vs 0.4–1.5% TP targets) — the 0.6% fee
floor consumes the entire TP range on most setups.

The functions here are preserved for reference and for tests that validate legacy
behaviour.  They are no longer called by the main trading loop.  The active strategy
is DCA + Grid, coordinated from src/signals.py and src/dca_strategy.py /
src/grid_strategy.py.
"""

import logging
from typing import Dict
from typing import Tuple

import pandas as pd

from src.config import Config
from src.indicators import ema
from src.indicators import orderbook_imbalance
from src.indicators import rsi
from src.indicators import volume_zscore

logger = logging.getLogger(__name__)


def should_enter_long(
    symbol: str,
    data_feed,
    news_feed,
    config: Config = None,
) -> Tuple[bool, Dict]:
    """Decide whether to open a long position on this symbol.

    All eight conditions must be True for an entry signal. Each condition is
    evaluated as a separate boolean variable so the reasons dict is complete
    even when the overall signal is False.

    Args:
        symbol: Trading pair, e.g. 'BTC-USD'.
        data_feed: DataFeed instance with get_candles, get_orderbook, get_latest_price.
        news_feed: NewsFeed instance with get_sentiment_score, has_high_impact_news,
                   is_trending, is_healthy.
        config: Optional Config. Defaults are used for indicator periods.

    Returns:
        (entry_signal, reasons): tuple of (bool, dict of condition -> bool).
    """
    ema_short = config.ema_short_period if config is not None else 9
    ema_long = config.ema_long_period if config is not None else 21
    _rsi_period = config.rsi_period if config is not None else 14
    _vol_period = config.volume_zscore_period if config is not None else 20
    _ob_threshold = config.orderbook_imbalance_threshold if config is not None else 0.55
    _ob_depth = config.orderbook_depth if config is not None else 5

    candles = data_feed.get_candles(symbol)
    not_enough_candles = len(candles) < ema_long + 1
    if not_enough_candles:
        logger.warning("Not enough candles for %s to evaluate signals", symbol)
        empty_reasons = {
            "price_above_short_ema": False,
            "short_above_long_ema": False,
            "rsi_in_range": False,
            "volume_strong": False,
            "sentiment_not_negative": False,
            "no_high_impact_news": False,
            "not_trending": False,
            "book_favors_buyers": False,
            "news_healthy": False,
        }
        return False, empty_reasons

    prices = candles["close"]
    volumes = candles["volume"]
    orderbook = data_feed.get_orderbook(symbol)

    latest_price = prices.iloc[-1]
    ema_short_series = ema(prices, ema_short)
    ema_long_series = ema(prices, ema_long)
    ema_short_value = ema_short_series.iloc[-1]
    ema_long_value = ema_long_series.iloc[-1]

    price_above_short_ema = latest_price > ema_short_value
    short_above_long_ema = ema_short_value > ema_long_value

    rsi_series = rsi(prices, _rsi_period)
    rsi_value = rsi_series.iloc[-1]
    rsi_in_range = rsi_value >= 40.0 and rsi_value <= 65.0

    volume_z = volume_zscore(volumes, _vol_period)
    volume_strong = volume_z > 1.0

    sentiment_score = news_feed.get_sentiment_score(symbol, lookback_minutes=15)
    sentiment_not_negative = sentiment_score >= 0.0

    high_impact_present = news_feed.has_high_impact_news(symbol, lookback_minutes=5)
    no_high_impact_news = not high_impact_present

    trending = news_feed.is_trending(symbol)
    not_trending = not trending

    imbalance = orderbook_imbalance(orderbook["bids"], orderbook["asks"], depth=_ob_depth)
    book_favors_buyers = imbalance > _ob_threshold

    news_healthy = news_feed.is_healthy()

    all_conditions_met = (
        price_above_short_ema
        and short_above_long_ema
        and rsi_in_range
        and volume_strong
        and sentiment_not_negative
        and no_high_impact_news
        and not_trending
        and book_favors_buyers
        and news_healthy
    )

    reasons = {
        "price_above_short_ema": bool(price_above_short_ema),
        "short_above_long_ema": bool(short_above_long_ema),
        "rsi_in_range": bool(rsi_in_range),
        "volume_strong": bool(volume_strong),
        "sentiment_not_negative": bool(sentiment_not_negative),
        "no_high_impact_news": bool(no_high_impact_news),
        "not_trending": bool(not_trending),
        "book_favors_buyers": bool(book_favors_buyers),
        "news_healthy": bool(news_healthy),
    }

    return bool(all_conditions_met), reasons


def should_exit_early(
    position: Dict,
    current_price: float,
    data_feed,
    news_feed,
    config: Config = None,
) -> Tuple[bool, str]:
    """Decide whether to exit a position early before TP or SL is hit.

    Triggers an early exit if:
    - High-impact news appears while the position is open.
    - The short EMA crosses below the long EMA (trend reversal).

    Args:
        position: Dict with 'symbol', 'entry_price', and other trade fields.
        current_price: Current live price.
        data_feed: DataFeed instance.
        news_feed: NewsFeed instance.
        config: Optional Config.

    Returns:
        (should_exit, reason_string): bool and human-readable reason.
    """
    symbol = position["symbol"]

    high_impact_appeared = news_feed.has_high_impact_news(symbol, lookback_minutes=5)
    if high_impact_appeared:
        return True, "high_impact_news_appeared"

    _ema_short = config.ema_short_period if config is not None else 9
    _ema_long = config.ema_long_period if config is not None else 21

    candles = data_feed.get_candles(symbol)
    not_enough_candles = len(candles) < _ema_long + 1
    if not_enough_candles:
        return False, "insufficient_data"

    prices = candles["close"]
    ema_short_series = ema(prices, _ema_short)
    ema_long_series = ema(prices, _ema_long)
    ema_short_value = float(ema_short_series.iloc[-1])
    ema_long_value = float(ema_long_series.iloc[-1])

    trend_reversed = ema_short_value < ema_long_value
    if trend_reversed:
        return True, "trend_reversal_ema_crossover"

    return False, "no_exit_trigger"
