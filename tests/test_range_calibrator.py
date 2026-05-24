"""Tests for src/range_calibrator.py."""

import math
from datetime import datetime
from typing import Dict

import pandas as pd
import pytest

from src.range_calibrator import compute_grid_range_from_candles
from src.range_calibrator import RangeCalibrator


def _make_candles(closes) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame from a list of close prices."""
    rows = []
    for i, close in enumerate(closes):
        rows.append({
            "time": i * 86400,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1000.0,
        })
    return pd.DataFrame(rows)


class TestComputeGridRangeFromCandles:
    """Unit tests for compute_grid_range_from_candles."""

    def test_known_input_produces_correct_bounds(self):
        """Given prices [100, 110, 90, 100, 100] the bounds match manual calculation."""
        closes = [100.0, 110.0, 90.0, 100.0, 100.0]
        df = _make_candles(closes)
        result = compute_grid_range_from_candles(df, num_std=2.0)

        mean_val = sum(closes) / len(closes)
        variance = sum((c - mean_val) ** 2 for c in closes) / (len(closes) - 1)
        std_val = math.sqrt(variance)
        expected_upper = mean_val + 2.0 * std_val
        expected_lower = mean_val - 2.0 * std_val

        assert abs(result["upper"] - expected_upper) < 1e-6
        assert abs(result["lower"] - expected_lower) < 1e-6
        assert abs(result["mid"] - mean_val) < 1e-6

    def test_result_contains_all_required_keys(self):
        """Return dict must have upper, lower, mid, computed_at."""
        df = _make_candles([50000.0, 51000.0, 49000.0])
        result = compute_grid_range_from_candles(df)
        assert "upper" in result
        assert "lower" in result
        assert "mid" in result
        assert "computed_at" in result

    def test_lower_is_floored_at_zero(self):
        """If calculated lower < 0, it should be clamped to 0."""
        df = _make_candles([1.0, 100.0])
        result = compute_grid_range_from_candles(df, num_std=50.0)
        assert result["lower"] >= 0.0

    def test_single_candle_std_is_zero(self):
        """With only one candle, std is 0 so upper == lower == mid."""
        df = _make_candles([2000.0])
        result = compute_grid_range_from_candles(df)
        assert result["upper"] == result["mid"]
        assert result["lower"] == result["mid"]

    def test_upper_always_greater_than_or_equal_to_lower(self):
        """Upper bound must never be below the lower bound."""
        df = _make_candles([3000.0, 3200.0, 2900.0, 3100.0, 3050.0])
        result = compute_grid_range_from_candles(df)
        assert result["upper"] >= result["lower"]

    def test_empty_dataframe_raises(self):
        """Passing an empty DataFrame should raise ValueError."""
        df = pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError):
            compute_grid_range_from_candles(df)

    def test_computed_at_is_iso_timestamp_string(self):
        """computed_at should be a valid ISO 8601 timestamp string."""
        df = _make_candles([50000.0])
        result = compute_grid_range_from_candles(df)
        parsed = datetime.fromisoformat(result["computed_at"])
        assert isinstance(parsed, datetime)

    def test_num_std_one_produces_narrower_range_than_two(self):
        """num_std=1 should produce a strictly narrower range than num_std=2."""
        closes = [100.0, 120.0, 80.0, 110.0, 90.0, 105.0]
        df = _make_candles(closes)
        range_1std = compute_grid_range_from_candles(df, num_std=1.0)
        range_2std = compute_grid_range_from_candles(df, num_std=2.0)
        width_1 = range_1std["upper"] - range_1std["lower"]
        width_2 = range_2std["upper"] - range_2std["lower"]
        assert width_1 < width_2


class FakeExchangeWithDailyCandles:
    """Exchange stub that returns a fixed candles DataFrame."""

    def __init__(self, closes) -> None:
        self._df = _make_candles(closes)

    def get_daily_candles(self, symbol: str, days: int) -> pd.DataFrame:
        return self._df.head(days)


class TestRangeCalibratorClass:
    """Tests for the RangeCalibrator class."""

    def _make_config(self, bb_period_days: int = 5, bb_std: float = 2.0):
        """Return a minimal config stub."""
        from src.config import _default_strategy_config
        from src.config import Config
        cfg = Config(
            mode="paper",
            coinbase_api_key_name="",
            coinbase_private_key="",
            anthropic_api_key="key",
            discord_webhook_url="https://discord.com/api/webhooks/test",
            symbols=["ETH-USD"],
            risk_per_trade=0.005,
            take_profit_pct=0.004,
            stop_loss_pct=0.0025,
            trailing_activation_pct=0.002,
            daily_loss_circuit_breaker=0.02,
            max_trades_per_day=20,
            cooldown_after_loss_minutes=15,
            paper_starting_equity=10000.0,
            paper_maker_fee_pct=0.004,
            paper_taker_fee_pct=0.006,
        )
        cfg.strategy.grid.bb_period_days = bb_period_days
        cfg.strategy.grid.bb_std = bb_std
        return cfg

    def test_compute_range_returns_dict(self):
        """compute_range should return the expected dict keys."""
        exchange = FakeExchangeWithDailyCandles([2000.0, 2100.0, 1900.0, 2050.0, 1980.0])
        config = self._make_config()
        calibrator = RangeCalibrator(config, exchange)
        result = calibrator.compute_range("ETH-USD")
        assert "upper" in result
        assert "lower" in result
        assert "mid" in result

    def test_get_last_range_is_none_before_first_compute(self):
        """Before any compute_range call, get_last_range should return None."""
        exchange = FakeExchangeWithDailyCandles([2000.0])
        config = self._make_config()
        calibrator = RangeCalibrator(config, exchange)
        assert calibrator.get_last_range() is None

    def test_get_last_range_returns_last_result(self):
        """After compute_range, get_last_range should return the same dict."""
        exchange = FakeExchangeWithDailyCandles([2000.0, 2100.0, 1900.0])
        config = self._make_config()
        calibrator = RangeCalibrator(config, exchange)
        result = calibrator.compute_range("ETH-USD")
        cached = calibrator.get_last_range()
        assert cached is result
