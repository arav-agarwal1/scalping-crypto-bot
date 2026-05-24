"""Tests for the DCA+Grid circuit breaker additions in src/risk.py."""

from src.config import Config
from src.risk import RiskManager


def _make_config(**overrides) -> Config:
    """Create a Config with test defaults.  Strategy defaults from _default_strategy_config."""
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


class TestTotalDrawdownHalt:
    """Tests for check_total_drawdown_halt at exactly the -20% threshold."""

    def test_halt_fires_at_exactly_20_pct_below_peak(self):
        """Drawdown of exactly 20% should trip the halt breaker."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.peak_equity = 10000.0
        should_halt, reason = risk.check_total_drawdown_halt(current_equity=8000.0)
        assert should_halt is True
        assert "Drawdown halt" in reason

    def test_halt_fires_at_more_than_20_pct_below_peak(self):
        """Drawdown of 25% should also trip the halt breaker."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.peak_equity = 10000.0
        should_halt, reason = risk.check_total_drawdown_halt(current_equity=7500.0)
        assert should_halt is True

    def test_halt_does_not_fire_just_below_20_pct(self):
        """Drawdown of 19.9% should not trip the halt breaker."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.peak_equity = 10000.0
        should_halt, reason = risk.check_total_drawdown_halt(current_equity=8010.0)
        assert should_halt is False

    def test_no_peak_established_does_not_halt(self):
        """When peak_equity is zero (uninitialized), halt must not fire."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=0.0)
        risk.peak_equity = 0.0
        should_halt, reason = risk.check_total_drawdown_halt(current_equity=1000.0)
        assert should_halt is False

    def test_update_peak_equity_advances_peak(self):
        """update_peak_equity should raise the peak when equity is a new high."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.update_peak_equity(12000.0)
        assert risk.peak_equity == 12000.0

    def test_update_peak_equity_does_not_lower_peak(self):
        """update_peak_equity must not reduce the peak when equity falls."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.update_peak_equity(12000.0)
        risk.update_peak_equity(8000.0)
        assert risk.peak_equity == 12000.0


class TestPerTickerExposureCap:
    """Tests for check_per_ticker_exposure."""

    def test_under_cap_returns_true(self):
        """Position value at 50% of allocation should be under the 80% cap."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        under_cap, reason = risk.check_per_ticker_exposure(
            ticker_position_value=2000.0,
            sub_strategy_allocation=4000.0,
            cap_pct=0.80,
        )
        assert under_cap is True

    def test_exactly_at_cap_returns_false(self):
        """Position value at exactly 80% of allocation should block the buy."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        under_cap, reason = risk.check_per_ticker_exposure(
            ticker_position_value=3200.0,
            sub_strategy_allocation=4000.0,
            cap_pct=0.80,
        )
        assert under_cap is False

    def test_above_cap_returns_false(self):
        """Position value above cap should always block the buy."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        under_cap, reason = risk.check_per_ticker_exposure(
            ticker_position_value=3500.0,
            sub_strategy_allocation=4000.0,
            cap_pct=0.80,
        )
        assert under_cap is False
        assert "cap" in reason.lower()

    def test_zero_allocation_returns_false(self):
        """If allocation is zero, cap check must not divide by zero — returns False."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        under_cap, reason = risk.check_per_ticker_exposure(
            ticker_position_value=100.0,
            sub_strategy_allocation=0.0,
            cap_pct=0.80,
        )
        assert under_cap is False

    def test_uses_config_default_cap_when_not_specified(self):
        """Omitting cap_pct should fall back to config.strategy.risk.per_ticker_exposure_cap_pct."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        # Default cap is 0.80 per _default_strategy_config
        under_cap, reason = risk.check_per_ticker_exposure(
            ticker_position_value=1000.0,
            sub_strategy_allocation=4000.0,
        )
        assert under_cap is True


class TestMaxGridBuysPerDay:
    """Tests for can_grid_buy daily limit."""

    def test_under_limit_returns_true(self):
        """Under the daily max should return True."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.config.strategy.risk.max_grid_buys_per_day = 30
        can_buy, reason = risk.can_grid_buy()
        assert can_buy is True

    def test_at_limit_returns_false(self):
        """After recording max_grid_buys_per_day buys the next must be blocked."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.config.strategy.risk.max_grid_buys_per_day = 5
        for _ in range(5):
            risk.record_grid_buy()
        can_buy, reason = risk.can_grid_buy()
        assert can_buy is False
        assert "Max grid buys" in reason

    def test_record_grid_buy_increments_counter(self):
        """record_grid_buy should increment grid_buys_today."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        risk.record_grid_buy()
        risk.record_grid_buy()
        assert risk.grid_buys_today == 2

    def test_reset_for_new_day_clears_grid_buy_count(self):
        """reset_for_new_day should reset grid_buys_today to zero."""
        config = _make_config()
        risk = RiskManager(config, starting_equity=10000.0)
        for _ in range(10):
            risk.record_grid_buy()
        risk.reset_for_new_day(equity=10000.0)
        assert risk.grid_buys_today == 0
