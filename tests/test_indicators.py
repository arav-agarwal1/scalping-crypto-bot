"""Tests for src/indicators.py."""

import numpy as np
import pandas as pd
import pytest

from src.indicators import bollinger_position
from src.indicators import ema
from src.indicators import orderbook_imbalance
from src.indicators import rsi
from src.indicators import volume_zscore


class TestRsi:
    """Tests for the rsi() function."""

    def test_flat_price_series_rsi_near_50(self):
        """A flat price series has no gains or losses, so RSI should be near 50."""
        prices = pd.Series([100.0] * 50)
        rsi_series = rsi(prices, period=14)
        rsi_value = float(rsi_series.iloc[-1])
        assert abs(rsi_value - 50.0) < 5.0, f"Expected RSI near 50 for flat series, got {rsi_value}"

    def test_monotonically_increasing_rsi_above_90(self):
        """A steadily rising price series should produce RSI above 90."""
        prices = pd.Series([float(i) for i in range(1, 101)])
        rsi_series = rsi(prices, period=14)
        rsi_value = float(rsi_series.iloc[-1])
        assert rsi_value > 90.0, f"Expected RSI > 90 for all-up series, got {rsi_value}"

    def test_monotonically_decreasing_rsi_below_10(self):
        """A steadily falling price series should produce RSI below 10."""
        prices = pd.Series([float(i) for i in range(100, 0, -1)])
        rsi_series = rsi(prices, period=14)
        rsi_value = float(rsi_series.iloc[-1])
        assert rsi_value < 10.0, f"Expected RSI < 10 for all-down series, got {rsi_value}"


class TestEma:
    """Tests for the ema() function."""

    def test_ema_of_constant_series_equals_constant(self):
        """EMA of a constant price series should equal that constant."""
        constant_price = 42.0
        prices = pd.Series([constant_price] * 50)
        ema_series = ema(prices, period=9)
        ema_value = float(ema_series.iloc[-1])
        assert abs(ema_value - constant_price) < 0.001, (
            f"Expected EMA of constant {constant_price} to equal {constant_price}, got {ema_value}"
        )

    def test_ema_responds_to_upward_movement(self):
        """EMA should be below price in a rising series."""
        prices = pd.Series([float(i) for i in range(1, 51)])
        ema_series = ema(prices, period=9)
        latest_price = float(prices.iloc[-1])
        latest_ema = float(ema_series.iloc[-1])
        assert latest_ema < latest_price, (
            f"Expected EMA to lag price in uptrend, but EMA={latest_ema} >= price={latest_price}"
        )


class TestVolumeZscore:
    """Tests for the volume_zscore() function."""

    def test_known_sequence_produces_known_zscore(self):
        """Hand-computed z-score check with a known input sequence."""
        volumes = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0,
                             10.0, 10.0, 10.0, 10.0, 10.0,
                             10.0, 10.0, 10.0, 10.0, 10.0,
                             10.0, 10.0, 10.0, 10.0, 30.0])
        z = volume_zscore(volumes, period=20)
        window_values = [10.0] * 19 + [30.0]
        mean_val = sum(window_values) / 20
        variance = sum((v - mean_val) ** 2 for v in window_values) / 19
        std_val = variance ** 0.5
        expected_z = (30.0 - mean_val) / std_val
        assert abs(z - expected_z) < 0.01, f"Expected z={expected_z:.4f}, got z={z:.4f}"

    def test_insufficient_data_returns_zero(self):
        """If fewer bars than the period, return 0.0."""
        volumes = pd.Series([10.0, 20.0, 30.0])
        z = volume_zscore(volumes, period=20)
        assert z == 0.0

    def test_all_equal_volumes_returns_zero(self):
        """Flat volumes have std=0, so z-score should be 0."""
        volumes = pd.Series([5.0] * 30)
        z = volume_zscore(volumes, period=20)
        assert z == 0.0


class TestOrderbookImbalance:
    """Tests for the orderbook_imbalance() function."""

    def test_equal_bid_ask_sizes_returns_half(self):
        """Equal bid and ask sizes should produce 0.5."""
        bids = [(100.0, 1.0), (99.0, 1.0), (98.0, 1.0), (97.0, 1.0), (96.0, 1.0)]
        asks = [(101.0, 1.0), (102.0, 1.0), (103.0, 1.0), (104.0, 1.0), (105.0, 1.0)]
        result = orderbook_imbalance(bids, asks, depth=5)
        assert abs(result - 0.5) < 0.001, f"Expected 0.5 for equal book, got {result}"

    def test_all_bids_no_asks_returns_one(self):
        """Bids only, no asks → imbalance = 1.0."""
        bids = [(100.0, 5.0), (99.0, 5.0)]
        asks = []
        result = orderbook_imbalance(bids, asks, depth=5)
        assert result == 1.0, f"Expected 1.0 for bids-only, got {result}"

    def test_all_asks_no_bids_returns_zero(self):
        """Asks only, no bids → imbalance = 0.0."""
        bids = []
        asks = [(101.0, 5.0), (102.0, 5.0)]
        result = orderbook_imbalance(bids, asks, depth=5)
        assert result == 0.0, f"Expected 0.0 for asks-only, got {result}"

    def test_empty_book_returns_half(self):
        """Empty book → 0.5 (neutral default)."""
        result = orderbook_imbalance([], [], depth=5)
        assert result == 0.5, f"Expected 0.5 for empty book, got {result}"

    def test_depth_limits_levels_used(self):
        """Only the top `depth` levels should count, ignoring deeper ones."""
        bids = [(100.0, 10.0), (99.0, 1.0), (98.0, 1.0), (97.0, 1.0), (96.0, 1.0),
                (95.0, 1000.0)]
        asks = [(101.0, 10.0), (102.0, 1.0), (103.0, 1.0), (104.0, 1.0), (105.0, 1.0),
                (106.0, 1000.0)]
        result_d5 = orderbook_imbalance(bids, asks, depth=5)
        assert abs(result_d5 - 0.5) < 0.001, (
            f"Expected balanced book at depth=5, got {result_d5}"
        )
