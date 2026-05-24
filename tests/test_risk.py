"""Tests for src/risk.py."""

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import List
from typing import Optional

import pytest

from src.config import Config
from src.risk import RiskManager


def _make_config(**overrides) -> Config:
    """Create a Config with test-friendly defaults."""
    defaults = dict(
        mode="paper",
        coinbase_api_key_name="",
        coinbase_private_key="",
        anthropic_api_key="test-key",
        discord_webhook_url="https://discord.com/api/webhooks/test",
        symbols=["BTC-USD"],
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
    defaults.update(overrides)
    return Config(**defaults)


class TestDailyLossBreaker:
    """Tests for the daily loss circuit breaker."""

    def test_loss_exactly_at_threshold_triggers_breaker(self):
        """A realized loss of exactly 2% of starting equity should trip the breaker."""
        config = _make_config(daily_loss_circuit_breaker=0.02)
        risk = RiskManager(config, starting_equity=10000.0)
        risk.record_trade_close(pnl=-200.01)
        can_open, reason = risk.can_open_position(current_equity=9800.0)
        assert can_open is False
        assert "Daily loss" in reason

    def test_loss_just_below_threshold_does_not_trigger(self):
        """A loss of just under 2% should not trip the circuit breaker."""
        config = _make_config(daily_loss_circuit_breaker=0.02)
        risk = RiskManager(config, starting_equity=10000.0)
        risk.record_trade_close(pnl=-199.99)
        # Move last_loss_time into the past so cooldown doesn't block the check
        risk.last_loss_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
        can_open, reason = risk.can_open_position(current_equity=9800.0)
        assert can_open is True

    def test_no_loss_does_not_trigger(self):
        """With no trades, the daily loss breaker should not fire."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is True


class TestMaxTradesBreaker:
    """Tests for the maximum daily trades circuit breaker."""

    def test_max_trades_fires_at_21st_trade(self):
        """Opening a 21st position when max is 20 should be blocked."""
        config = _make_config(max_trades_per_day=20)
        risk = RiskManager(config, starting_equity=10000.0)
        for _ in range(20):
            risk.record_trade_open()
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is False
        assert "Max trades" in reason

    def test_exactly_max_trades_is_blocked(self):
        """After recording exactly max_trades_per_day opens, next should be blocked."""
        config = _make_config(max_trades_per_day=5)
        risk = RiskManager(config, starting_equity=10000.0)
        for _ in range(5):
            risk.record_trade_open()
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is False

    def test_one_below_max_trades_is_allowed(self):
        """One trade below the daily max should still be allowed."""
        config = _make_config(max_trades_per_day=20)
        risk = RiskManager(config, starting_equity=10000.0)
        for _ in range(19):
            risk.record_trade_open()
            # Close immediately so open position count stays at 0
            risk.record_trade_close(pnl=5.0)
        # Push last_loss_time into past so cooldown doesn't block
        risk.last_loss_time = None
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is True


class TestCooldownBreaker:
    """Tests for the cooldown period after a loss."""

    def test_cooldown_fires_14_minutes_after_loss(self):
        """14 minutes after a loss (with 15-minute cooldown), position should be blocked."""
        config = _make_config(cooldown_after_loss_minutes=15)
        risk = RiskManager(config, starting_equity=10000.0)
        fourteen_minutes_ago = datetime.now(tz=timezone.utc) - timedelta(minutes=14)
        risk.last_loss_time = fourteen_minutes_ago
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is False
        assert "Cooldown" in reason

    def test_cooldown_clears_at_16_minutes_after_loss(self):
        """16 minutes after a loss (with 15-minute cooldown), position should be allowed."""
        config = _make_config(cooldown_after_loss_minutes=15)
        risk = RiskManager(config, starting_equity=10000.0)
        sixteen_minutes_ago = datetime.now(tz=timezone.utc) - timedelta(minutes=16)
        risk.last_loss_time = sixteen_minutes_ago
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is True

    def test_no_loss_recorded_cooldown_passes(self):
        """With no loss ever recorded, the cooldown breaker should not fire."""
        config = _make_config(cooldown_after_loss_minutes=15)
        risk = RiskManager(config, starting_equity=10000.0)
        can_open, reason = risk.can_open_position(current_equity=10000.0)
        assert can_open is True


class TestPositionSizing:
    """Tests for position size calculation."""

    def test_known_input_produces_correct_size(self):
        """With equity=10000, risk=0.5%, stop=0.25% from entry, verify formula."""
        config = _make_config(risk_per_trade=0.005)
        risk = RiskManager(config, starting_equity=10000.0)

        equity = 10000.0
        entry_price = 50000.0
        stop_price = entry_price * (1.0 - 0.0025)

        size = risk.calculate_position_size(equity, entry_price, stop_price)

        risk_dollars = equity * 0.005
        stop_distance = entry_price - stop_price
        expected_size = risk_dollars / stop_distance
        assert abs(size - expected_size) < 0.00000001, (
            f"Expected size {expected_size}, got {size}"
        )

    def test_stop_above_entry_raises(self):
        """stop_price >= entry_price should raise ValueError."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        with pytest.raises(ValueError):
            risk.calculate_position_size(10000.0, 50000.0, 50001.0)

    def test_risk_capped_at_half_percent(self):
        """risk_per_trade above 0.5% should be capped at 0.5%."""
        config = _make_config(risk_per_trade=0.02)
        risk = RiskManager(config, starting_equity=10000.0)
        entry_price = 50000.0
        stop_price = 49875.0
        size = risk.calculate_position_size(10000.0, entry_price, stop_price)

        capped_risk_dollars = 10000.0 * 0.005
        stop_distance = entry_price - stop_price
        expected_size = capped_risk_dollars / stop_distance
        assert abs(size - expected_size) < 0.00000001
