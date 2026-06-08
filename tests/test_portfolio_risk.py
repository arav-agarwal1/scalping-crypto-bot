"""Tests for PortfolioRiskManager in src/risk.py."""

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from src.risk import PortfolioRiskManager


class TestQuarterKellyFraction:
    """Tests for quarter_kelly_fraction()."""

    def test_positive_edge_is_capped(self):
        """A strong edge gives quarter-Kelly above the cap, so it is capped at 0.05."""
        manager = PortfolioRiskManager()
        # full = (2*0.6 - 0.4)/2 = 0.4; quarter = 0.10; capped to 0.05.
        fraction = manager.quarter_kelly_fraction(win_rate=0.6, reward_risk_ratio=2.0)
        assert abs(fraction - 0.05) < 1e-12

    def test_moderate_edge_uncapped(self):
        """A small edge produces an uncapped quarter-Kelly fraction."""
        manager = PortfolioRiskManager()
        # full = (1*0.55 - 0.45)/1 = 0.10; quarter = 0.025.
        fraction = manager.quarter_kelly_fraction(win_rate=0.55, reward_risk_ratio=1.0)
        assert abs(fraction - 0.025) < 1e-12

    def test_negative_edge_floored_to_zero(self):
        """A losing edge floors the fraction at 0.0 (no position)."""
        manager = PortfolioRiskManager()
        fraction = manager.quarter_kelly_fraction(win_rate=0.3, reward_risk_ratio=1.0)
        assert fraction == 0.0

    def test_non_positive_ratio_returns_zero(self):
        """A non-positive reward/risk ratio returns 0.0."""
        manager = PortfolioRiskManager()
        assert manager.quarter_kelly_fraction(win_rate=0.6, reward_risk_ratio=0.0) == 0.0
        assert manager.quarter_kelly_fraction(win_rate=0.6, reward_risk_ratio=-1.0) == 0.0


class TestPositionSize:
    """Tests for position_size()."""

    def test_known_quantity(self):
        """$10k at 5% / $2000 price = 0.25 base units."""
        manager = PortfolioRiskManager()
        quantity = manager.position_size(equity=10000.0, kelly_fraction=0.05, price=2000.0)
        assert abs(quantity - 0.25) < 1e-9

    def test_non_positive_price_returns_zero(self):
        """A non-positive price returns 0.0."""
        manager = PortfolioRiskManager()
        assert manager.position_size(equity=10000.0, kelly_fraction=0.05, price=0.0) == 0.0


class TestCircuitBreaker:
    """Tests for check_circuit_breaker()."""

    def test_fires_exactly_at_threshold(self):
        """Equity at exactly peak*0.95 trips the breaker."""
        manager = PortfolioRiskManager(circuit_breaker_pct=0.95)
        breached = manager.check_circuit_breaker(current_equity=9500.0, peak_equity=10000.0)
        assert breached is True

    def test_does_not_fire_above_threshold(self):
        """Equity just above the threshold does not trip the breaker."""
        manager = PortfolioRiskManager(circuit_breaker_pct=0.95)
        breached = manager.check_circuit_breaker(current_equity=9500.01, peak_equity=10000.0)
        assert breached is False

    def test_no_peak_returns_false(self):
        """A non-positive peak means nothing to protect."""
        manager = PortfolioRiskManager()
        assert manager.check_circuit_breaker(current_equity=100.0, peak_equity=0.0) is False


class TestCooldown:
    """Tests for the cooldown helpers."""

    def test_cooldown_lifecycle(self):
        """Cooldown is inactive before start, active within window, inactive after."""
        manager = PortfolioRiskManager(cooldown_hours=12)
        now = datetime(2026, 6, 8, 12, 0, 0, tzinfo=timezone.utc)

        assert manager.is_in_cooldown(now) is False

        manager.start_cooldown(now)
        assert manager.is_in_cooldown(now + timedelta(hours=1)) is True
        assert manager.is_in_cooldown(now + timedelta(hours=11, minutes=59)) is True
        assert manager.is_in_cooldown(now + timedelta(hours=12, minutes=1)) is False


class TestAtrStopPrice:
    """Tests for atr_stop_price()."""

    def test_default_multiplier(self):
        """Stop = entry - 1.5 * ATR by default."""
        manager = PortfolioRiskManager()
        stop = manager.atr_stop_price(entry_price=2000.0, atr_value=10.0)
        assert abs(stop - 1985.0) < 1e-9

    def test_custom_multiplier(self):
        """A custom multiplier widens the stop distance."""
        manager = PortfolioRiskManager()
        stop = manager.atr_stop_price(entry_price=2000.0, atr_value=10.0, multiplier=2.0)
        assert abs(stop - 1980.0) < 1e-9


class TestBlendedKellyInputs:
    """Tests for blended_kelly_inputs()."""

    def _manager(self) -> PortfolioRiskManager:
        return PortfolioRiskManager(
            seed_win_rate=0.5,
            seed_reward_risk=1.5,
            kelly_full_weight_trades=10,
        )

    def test_no_trades_returns_seeds(self):
        """With no completed trades the seeds are returned unchanged."""
        manager = self._manager()
        win_rate, reward_risk = manager.blended_kelly_inputs([])
        assert win_rate == 0.5
        assert reward_risk == 1.5

    def test_half_weight_blend(self):
        """5 of 10 full-weight trades blends seeds and rolling stats 50/50."""
        manager = self._manager()
        trades = [
            {"pnl": 10.0},
            {"pnl": 10.0},
            {"pnl": 10.0},
            {"pnl": -5.0},
            {"pnl": -5.0},
        ]
        # rolling win rate = 3/5 = 0.6; rolling reward/risk = 10 / 5 = 2.0; weight = 0.5.
        win_rate, reward_risk = manager.blended_kelly_inputs(trades)
        assert abs(win_rate - 0.55) < 1e-9
        assert abs(reward_risk - 1.75) < 1e-9

    def test_full_weight_uses_rolling_only(self):
        """At/above the full-weight count the blend equals the rolling stats."""
        manager = self._manager()
        trades = []
        for _ in range(6):
            trades.append({"pnl": 10.0})
        for _ in range(4):
            trades.append({"pnl": -5.0})
        # n = 10 = full weight; win rate = 0.6; reward/risk = 10/5 = 2.0.
        win_rate, reward_risk = manager.blended_kelly_inputs(trades)
        assert abs(win_rate - 0.6) < 1e-9
        assert abs(reward_risk - 2.0) < 1e-9

    def test_open_trades_ignored(self):
        """Trades with pnl=None are excluded from the rolling stats."""
        manager = self._manager()
        trades = [{"pnl": None}, {"pnl": None}]
        win_rate, reward_risk = manager.blended_kelly_inputs(trades)
        assert win_rate == 0.5
        assert reward_risk == 1.5
