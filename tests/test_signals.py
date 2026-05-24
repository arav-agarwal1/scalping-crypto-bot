"""Tests for src/signals.py — entry signal logic with fake data_feed and news_feed."""

import math
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from src.signals import should_enter_long


class FakeNewsFeed:
    """Controllable stub for NewsFeed."""

    def __init__(
        self,
        sentiment_score: float = 0.5,
        high_impact: bool = False,
        trending: bool = False,
        healthy: bool = True,
    ) -> None:
        self.sentiment_score = sentiment_score
        self.high_impact = high_impact
        self.trending = trending
        self.healthy = healthy

    def get_sentiment_score(self, symbol: str, lookback_minutes: int = 15) -> float:
        return self.sentiment_score

    def has_high_impact_news(self, symbol: str, lookback_minutes: int = 5) -> bool:
        return self.high_impact

    def is_trending(self, symbol: str) -> bool:
        return self.trending

    def is_healthy(self) -> bool:
        return self.healthy


class FakeDataFeed:
    """Controllable stub for DataFeed with synthetic candle data."""

    def __init__(self, candles_df: pd.DataFrame, orderbook: Dict) -> None:
        self._candles_df = candles_df
        self._orderbook = orderbook

    def get_candles(self, symbol: str) -> pd.DataFrame:
        return self._candles_df.copy()

    def get_orderbook(self, symbol: str) -> Dict:
        return self._orderbook.copy()

    def get_latest_price(self, symbol: str) -> float:
        if len(self._candles_df) == 0:
            return 0.0
        return float(self._candles_df["close"].iloc[-1])


def _build_passing_candles(n: int = 50) -> pd.DataFrame:
    """Build a candle DataFrame where all indicator conditions are satisfied.

    Uses a strictly alternating up/down pattern (+0.244 / -0.200) so that:
    - RSI steady-state ≈ 55 (in [40, 65]): 100 * 0.244 / (0.244 + 0.200)
    - Net drift ≈ +0.022/bar → EMA(9) leads EMA(21) by ~0.26 points
    - Price > EMA(9) on every up bar (last bar is forced up)
    - Volume z-score > 1: spike volume on the last bar
    """
    rows = []
    price = 100.0
    flat_volume = 10.0
    spike_volume = 35.0
    for i in range(n):
        is_last_bar = i == n - 1
        if is_last_bar:
            change = 0.244
            volume = spike_volume
        elif i % 2 == 0:
            change = 0.244
            volume = flat_volume
        else:
            change = -0.200
            volume = flat_volume
        price = price + change
        rows.append({
            "time": i * 60,
            "open": price - abs(change) * 0.5,
            "high": price + 0.05,
            "low": price - 0.05,
            "close": price,
            "volume": volume,
        })
    return pd.DataFrame(rows)


def _build_passing_orderbook() -> Dict:
    """Build an orderbook with imbalance > 0.55 (more bid volume)."""
    bids = [(99.0, 10.0), (98.5, 10.0), (98.0, 10.0), (97.5, 10.0), (97.0, 10.0)]
    asks = [(100.5, 5.0), (101.0, 5.0), (101.5, 5.0), (102.0, 5.0), (102.5, 5.0)]
    return {"bids": bids, "asks": asks}


class TestSignalBaseCase:
    """Tests that the entry signal fires when all conditions are met."""

    def test_all_conditions_met_produces_true_signal(self):
        """When every condition is satisfied, should_enter_long returns True."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed(sentiment_score=0.5, high_impact=False, trending=False, healthy=True)

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is True, f"Expected True signal. Reasons: {reasons}"

    def test_reasons_dict_has_all_keys(self):
        """The reasons dict must contain all 9 condition keys."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed()

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        expected_keys = {
            "price_above_short_ema",
            "short_above_long_ema",
            "rsi_in_range",
            "volume_strong",
            "sentiment_not_negative",
            "no_high_impact_news",
            "not_trending",
            "book_favors_buyers",
            "news_healthy",
        }
        assert set(reasons.keys()) == expected_keys


class TestSignalFlipConditions:
    """Tests that flipping one condition at a time drives the signal to False."""

    def test_negative_sentiment_flips_signal_false(self):
        """Negative sentiment score should block entry."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed(sentiment_score=-0.5)

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        assert reasons["sentiment_not_negative"] is False

    def test_high_impact_news_flips_signal_false(self):
        """High-impact news should block entry."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed(high_impact=True)

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        assert reasons["no_high_impact_news"] is False

    def test_trending_coin_flips_signal_false(self):
        """A trending coin should block entry (anti-FOMO)."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed(trending=True)

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        assert reasons["not_trending"] is False

    def test_unhealthy_news_feed_flips_signal_false(self):
        """An unhealthy news feed should block entry."""
        candles = _build_passing_candles(n=50)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed(healthy=False)

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        assert reasons["news_healthy"] is False

    def test_ask_heavy_orderbook_flips_signal_false(self):
        """Order book imbalance <= 0.55 (ask-heavy) should block entry."""
        candles = _build_passing_candles(n=50)
        # More ask volume → imbalance < 0.5
        bids = [(99.0, 2.0), (98.5, 2.0), (98.0, 2.0), (97.5, 2.0), (97.0, 2.0)]
        asks = [(100.5, 10.0), (101.0, 10.0), (101.5, 10.0), (102.0, 10.0), (102.5, 10.0)]
        ask_heavy_orderbook = {"bids": bids, "asks": asks}
        data_feed = FakeDataFeed(candles, ask_heavy_orderbook)
        news_feed = FakeNewsFeed()

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        assert reasons["book_favors_buyers"] is False

    def test_downtrend_candles_flips_ema_conditions_false(self):
        """A downtrending price series should fail the EMA trend conditions."""
        n = 50
        prices = [200.0 - i * 0.5 for i in range(n)]
        volumes = [10.0] * (n - 1) + [30.0]
        rows = [
            {"time": i * 60, "open": p, "high": p + 0.1, "low": p - 0.1, "close": p, "volume": v}
            for i, (p, v) in enumerate(zip(prices, volumes))
        ]
        candles = pd.DataFrame(rows)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed()

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        # At least one of the EMA conditions should be False
        ema_conditions_pass = reasons["price_above_short_ema"] and reasons["short_above_long_ema"]
        assert not ema_conditions_pass

    def test_insufficient_candles_returns_false(self):
        """Fewer than 22 candles should return False with all reasons False."""
        candles = _build_passing_candles(n=10)
        orderbook = _build_passing_orderbook()
        data_feed = FakeDataFeed(candles, orderbook)
        news_feed = FakeNewsFeed()

        signal, reasons = should_enter_long("BTC-USD", data_feed, news_feed)
        assert signal is False
        for key, value in reasons.items():
            assert value is False, f"Expected reason {key} to be False, got {value}"
