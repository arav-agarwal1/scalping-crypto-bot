"""Tests for src/grid_strategy.py."""

import asyncio
import tempfile
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional

import pandas as pd
import pytest

from src.config import Config
from src.config import GridConfig
from src.config import StrategyConfig
from src.config import StrategyRiskConfig
from src.config import DCAConfig
from src.config import SymbolAllocationConfig
from src.grid_strategy import GridStrategy
from src.grid_strategy import SingleGridState
from src.grid_strategy import _build_grid_levels
from src.grid_strategy import _compute_per_level_dollars
from src.grid_strategy import _ranges_overlap
from src.ledger import Ledger
from src.notifier import Notifier
from src.range_calibrator import RangeCalibrator


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

_TEST_SYMBOL = "ETH-USD"


def _make_config(**overrides) -> Config:
    defaults = dict(
        mode="paper",
        coinbase_api_key_name="",
        coinbase_private_key="",
        anthropic_api_key="test-key",
        discord_webhook_url="https://discord.com/api/webhooks/test",
        symbols=[_TEST_SYMBOL],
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
    cfg = Config(**defaults)
    cfg.strategy = StrategyConfig(
        mode="dca_grid",
        dca=DCAConfig(
            enabled=False,
            symbol="BTC-USD",
            allocation_pct=0.0,
            interval_hours=6,
            dollar_amount=25.0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
        ),
        grid=GridConfig(
            enabled=True,
            symbols=[SymbolAllocationConfig(symbol=_TEST_SYMBOL, allocation_pct=1.0)],
            levels=20,
            spacing_pct=0.015,
            bb_period_days=20,
            bb_std=2.0,
            recalibration_hour_utc=0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
            extension_halt_threshold=-1.0,
            extension_resume_hours=6,
            stop_loss_pct=0.020,
            trailing_activation_pct=0.010,
            trailing_distance_pct=0.007,
        ),
        risk=StrategyRiskConfig(
            total_drawdown_halt_pct=0.20,
            max_grid_buys_per_day=30,
            per_ticker_exposure_cap_pct=0.80,
        ),
    )
    return cfg


class RecordingExchange:
    """Exchange stub that records placed orders and supports simulated fills."""

    def __init__(self, price: float = 2000.0) -> None:
        self._price = price
        self.placed_buys: List[Dict] = []
        self.placed_sells: List[Dict] = []
        self.cancelled: List[str] = []
        self._orders: Dict[str, Dict] = {}

    def place_limit_buy(self, symbol: str, base_size: float, limit_price: float) -> str:
        import uuid
        order_id = "BUY-" + str(uuid.uuid4())[:8]
        self._orders[order_id] = {
            "status": "open",
            "side": "buy",
            "symbol": symbol,
            "base_size": base_size,
            "limit_price": limit_price,
            "filled_size": base_size,
            "average_filled_price": limit_price,
            "fee": limit_price * base_size * 0.006,
        }
        self.placed_buys.append({"order_id": order_id, "symbol": symbol, "price": limit_price, "size": base_size})
        return order_id

    def place_limit_sell(self, symbol: str, base_size: float, limit_price: float) -> str:
        import uuid
        order_id = "SELL-" + str(uuid.uuid4())[:8]
        self._orders[order_id] = {
            "status": "open",
            "side": "sell",
            "symbol": symbol,
            "base_size": base_size,
            "limit_price": limit_price,
            "filled_size": base_size,
            "average_filled_price": limit_price,
            "fee": limit_price * base_size * 0.006,
        }
        self.placed_sells.append({"order_id": order_id, "symbol": symbol, "price": limit_price, "size": base_size})
        return order_id

    def get_order(self, order_id: str) -> Dict:
        if order_id not in self._orders:
            raise KeyError(f"Order {order_id} not found")
        return self._orders[order_id]

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        self._orders.pop(order_id, None)
        return True

    def get_latest_price(self, symbol: str) -> float:
        return self._price

    def get_recent_candles(self, symbol: str, granularity_seconds: int, limit: int) -> pd.DataFrame:
        return pd.DataFrame([{
            "time": 1700000000,
            "open": self._price,
            "high": self._price,
            "low": self._price,
            "close": self._price,
            "volume": 1000.0,
        }])

    def simulate_fill(self, order_id: str) -> None:
        """Mark an order as filled so _check_for_fills picks it up."""
        if order_id in self._orders:
            self._orders[order_id]["status"] = "filled"


class FakeNewsFeed:
    def __init__(self, sentiment: float = 0.0, high_impact: bool = False):
        self.sentiment = sentiment
        self.high_impact = high_impact

    def get_sentiment_score(self, symbol, lookback_minutes=60):
        return self.sentiment

    def has_high_impact_news(self, symbol, lookback_minutes=60):
        return self.high_impact

    def is_trending(self, symbol):
        return False

    def is_healthy(self):
        return True


class FakeNotifier:
    def __init__(self):
        self.messages: List[str] = []

    async def notify_info(self, msg):
        self.messages.append(msg)

    async def notify_grid_setup(self, symbol, lower, upper, current_price, buys_placed):
        self.messages.append(f"grid_setup:{symbol}:{buys_placed}")

    async def notify_grid_multi_start(self, symbol_summaries):
        self.messages.append(f"grid_multi_start:{len(symbol_summaries)}")

    async def notify_grid_buy_fill(self, symbol, level, price, size):
        self.messages.append(f"buy_fill:{symbol}:{level}")

    async def notify_grid_cycle_complete(self, symbol, level, net_pnl):
        self.messages.append(f"cycle_complete:{symbol}:{level}")

    async def notify_trade_open(self, data):
        pass

    async def notify_trade_close(self, data):
        pass

    async def notify_circuit_breaker(self, reason):
        pass

    async def notify_error(self, msg):
        pass


class FakeRangeCalibrator:
    """Returns a fixed range without calling an exchange."""

    def __init__(self, lower: float, upper: float, mid: float, config) -> None:
        self._range = {"lower": lower, "upper": upper, "mid": mid, "computed_at": "2026-01-01T00:00:00+00:00"}
        self.config = config

    def compute_range(self, symbol: str) -> Dict:
        return self._range

    def get_last_range(self):
        return self._range


def _make_grid_strategy(tmp_path, sentiment=0.0, high_impact=False, price=2000.0):
    config = _make_config()
    ledger = Ledger(str(tmp_path / "grid_test.db"))
    exchange = RecordingExchange(price=price)
    news_feed = FakeNewsFeed(sentiment=sentiment, high_impact=high_impact)
    notifier = FakeNotifier()
    calibrator = FakeRangeCalibrator(lower=1500.0, upper=2500.0, mid=2000.0, config=config)
    strategy = GridStrategy(config, exchange, news_feed, ledger, notifier, calibrator)
    return strategy, exchange, news_feed, notifier, ledger


# ---------------------------------------------------------------------------
# Tests — allocation validation
# ---------------------------------------------------------------------------


class TestAllocationValidation:
    def test_allocations_must_sum_to_one(self):
        """_parse_strategy_config should raise ValueError when allocations != 1.0."""
        from src.config import _parse_strategy_config
        yaml_data = {
            "strategy": {
                "mode": "dca_grid",
                "dca": {"enabled": False},
                "grid": {
                    "enabled": True,
                    "symbols": [
                        {"symbol": "SOL-USD", "allocation_pct": 0.50},
                        {"symbol": "ETH-USD", "allocation_pct": 0.30},
                    ],
                },
                "risk": {},
            }
        }
        with pytest.raises(ValueError, match="allocations must sum to 1.0"):
            _parse_strategy_config(yaml_data)

    def test_valid_allocations_do_not_raise(self):
        """Four symbols summing to 1.0 should parse without error."""
        from src.config import _parse_strategy_config
        yaml_data = {
            "strategy": {
                "mode": "dca_grid",
                "dca": {"enabled": False},
                "grid": {
                    "enabled": True,
                    "symbols": [
                        {"symbol": "SOL-USD", "allocation_pct": 0.30},
                        {"symbol": "AVAX-USD", "allocation_pct": 0.25},
                        {"symbol": "LINK-USD", "allocation_pct": 0.25},
                        {"symbol": "ETH-USD", "allocation_pct": 0.20},
                    ],
                },
                "risk": {},
            }
        }
        cfg = _parse_strategy_config(yaml_data)
        assert len(cfg.grid.symbols) == 4


# ---------------------------------------------------------------------------
# Tests — pure helper functions
# ---------------------------------------------------------------------------


class TestPureHelpers:
    def test_build_grid_levels_length(self):
        """_build_grid_levels should return levels//2 prices."""
        levels = _build_grid_levels(current_price=2000.0, levels=20, spacing_pct=0.015)
        assert len(levels) == 10

    def test_build_grid_levels_monotonically_decreasing(self):
        """Each level price should be lower than the previous."""
        levels = _build_grid_levels(current_price=2000.0, levels=20, spacing_pct=0.015)
        for i in range(len(levels) - 1):
            assert levels[i] > levels[i + 1]

    def test_build_grid_levels_first_level_offset(self):
        """Level 0 price should be current_price * (1 - spacing_pct)."""
        levels = _build_grid_levels(current_price=2000.0, levels=20, spacing_pct=0.015)
        expected = 2000.0 * (1.0 - 0.015)
        assert abs(levels[0] - expected) < 0.001

    def test_compute_per_level_dollars(self):
        """Per-level dollars = equity / levels."""
        result = _compute_per_level_dollars(equity=4000.0, levels=20)
        assert abs(result - 200.0) < 0.001

    def test_compute_per_level_dollars_zero_levels_returns_zero(self):
        """Zero levels must not divide by zero."""
        result = _compute_per_level_dollars(equity=4000.0, levels=0)
        assert result == 0.0

    def test_ranges_overlap_true(self):
        """Overlapping ranges should return True."""
        assert _ranges_overlap(100.0, 200.0, 150.0, 300.0) is True

    def test_ranges_overlap_false(self):
        """Non-overlapping ranges should return False."""
        assert _ranges_overlap(100.0, 150.0, 200.0, 300.0) is False

    def test_ranges_overlap_touching_at_boundary(self):
        """Ranges that share exactly one endpoint should still be considered overlapping."""
        assert _ranges_overlap(100.0, 200.0, 200.0, 300.0) is True


# ---------------------------------------------------------------------------
# Tests — setup_grid
# ---------------------------------------------------------------------------


class TestSetupGrid:
    def test_setup_grid_places_buy_orders(self, tmp_path):
        """setup_grid should place levels//2 buy orders below current price."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=2000.0))
        assert len(exchange.placed_buys) == 10

    def test_setup_grid_buys_are_below_current_price(self, tmp_path):
        """All placed buy prices should be below current_price."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=2000.0))
        for buy in exchange.placed_buys:
            assert buy["price"] < 2000.0

    def test_bearish_sentiment_suppresses_setup_buys(self, tmp_path):
        """With bearish sentiment, setup_grid should not place any buy orders."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, sentiment=-0.5, price=2000.0)
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=2000.0))
        assert len(exchange.placed_buys) == 0

    def test_initial_setup_bypasses_sentiment_gate(self, tmp_path):
        """is_initial_setup=True should place buy orders even with bearish sentiment."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, sentiment=-0.5, price=2000.0)
        asyncio.run(
            strategy.setup_grid(
                _TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=2000.0, is_initial_setup=True
            )
        )
        assert len(exchange.placed_buys) > 0

    def test_setup_grid_populates_grids_state(self, tmp_path):
        """setup_grid should populate strategy.grids[symbol].buy_orders."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=2000.0))
        state = strategy.grids[_TEST_SYMBOL]
        assert len(state.buy_orders) == len(exchange.placed_buys)


# ---------------------------------------------------------------------------
# Tests — buy fill handling
# ---------------------------------------------------------------------------


class TestBuyFillHandling:
    def test_buy_fill_places_paired_sell(self, tmp_path):
        """handle_buy_fill should immediately place a limit sell one level above."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", meta))
        assert len(exchange.placed_sells) == 1

    def test_paired_sell_price_is_buy_price_plus_spacing(self, tmp_path):
        """Sell price should equal buy_price * (1 + spacing_pct)."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", meta))
        sell_price = exchange.placed_sells[0]["price"]
        expected_sell = 1970.0 * (1.0 + 0.015)
        assert abs(sell_price - expected_sell) < 0.001

    def test_buy_fill_records_to_ledger(self, tmp_path):
        """handle_buy_fill should write a grid trade entry to the ledger."""
        strategy, _, _, _, ledger = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 2, "price": 1940.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-002", meta))
        grid_trades = ledger.get_trades_by_strategy("grid", mode="paper")
        assert len(grid_trades) == 1
        assert grid_trades[0]["grid_level"] == 2

    def test_buy_fill_sends_notification(self, tmp_path):
        """handle_buy_fill should send a buy_fill notification."""
        strategy, _, _, notifier, _ = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", meta))
        assert any("buy_fill" in m for m in notifier.messages)


# ---------------------------------------------------------------------------
# Tests — sell fill handling
# ---------------------------------------------------------------------------


class TestSellFillHandling:
    def test_sell_fill_increments_completed_cycles(self, tmp_path):
        """handle_sell_fill should increment state.completed_cycles."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert state.completed_cycles == 1

    def test_sell_fill_accumulates_realized_pnl(self, tmp_path):
        """handle_sell_fill should add net PnL to state.realized_pnl."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert state.realized_pnl != 0.0

    def test_sell_fill_with_clear_sentiment_places_rebuy(self, tmp_path):
        """When sentiment is clear, a sell fill should trigger a new buy order."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, sentiment=0.0, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        initial_buys = len(exchange.placed_buys)
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert len(exchange.placed_buys) > initial_buys

    def test_sell_fill_with_bearish_sentiment_skips_rebuy(self, tmp_path):
        """With bearish sentiment after a sell fill, no rebuy should be placed."""
        strategy, exchange, news_feed, _, _ = _make_grid_strategy(tmp_path, sentiment=0.0, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        news_feed.sentiment = -0.5
        initial_buys = len(exchange.placed_buys)
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert len(exchange.placed_buys) == initial_buys

    def test_sell_fill_sends_cycle_complete_notification(self, tmp_path):
        """handle_sell_fill should send a cycle_complete notification."""
        strategy, exchange, _, notifier, _ = _make_grid_strategy(tmp_path, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert any("cycle_complete" in m for m in notifier.messages)


# ---------------------------------------------------------------------------
# Tests — recalibration
# ---------------------------------------------------------------------------


class TestRecalibration:
    def test_recalibrate_logs_grid_calibration_to_ledger(self, tmp_path):
        """recalibrate should record a grid_calibrations row."""
        strategy, _, _, _, ledger = _make_grid_strategy(tmp_path, price=2000.0)
        asyncio.run(strategy.recalibrate(_TEST_SYMBOL))
        cals = ledger.get_grid_calibrations(_TEST_SYMBOL)
        assert len(cals) >= 1
        assert cals[0]["lower_bound"] == 1500.0
        assert cals[0]["upper_bound"] == 2500.0

    def test_recalibrate_cancels_existing_buy_orders(self, tmp_path):
        """Recalibration should cancel all pending buy orders before replacing them."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, 1500.0, 2500.0, 2000.0))
        state = strategy.grids[_TEST_SYMBOL]
        initial_buy_ids = list(state.buy_orders.values())
        asyncio.run(strategy.recalibrate(_TEST_SYMBOL))
        for old_id in initial_buy_ids:
            assert old_id in exchange.cancelled

    def test_get_grid_state_structure(self, tmp_path):
        """get_grid_state should return dict with all required keys."""
        strategy, _, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        state_summary = strategy.get_grid_state()
        assert "active_buy_orders" in state_summary
        assert "active_sell_orders" in state_summary
        assert "completed_cycles" in state_summary
        assert "realized_pnl" in state_summary
        assert "total_fees" in state_summary
        assert "is_buy_paused" in state_summary
        assert "is_extension_halted" in state_summary
        assert "per_symbol" in state_summary

    def test_get_grid_state_per_symbol_key(self, tmp_path):
        """get_grid_state.per_symbol should contain a key for the test symbol."""
        strategy, _, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        state_summary = strategy.get_grid_state()
        assert _TEST_SYMBOL in state_summary["per_symbol"]


# ---------------------------------------------------------------------------
# Tests — extension halt safety check
# ---------------------------------------------------------------------------


class TestExtensionHalt:
    """Extension halt blocks buys when price falls > 1 band-width below lower BB."""

    def _make_strategy_with_range(self, tmp_path, lower: float, upper: float, price: float):
        """Return a strategy with state.current_range pre-set for extension tests."""
        strategy, exchange, news_feed, notifier, ledger = _make_grid_strategy(
            tmp_path, price=price
        )
        strategy.grids[_TEST_SYMBOL].current_range = {
            "lower": lower,
            "upper": upper,
            "mid": (lower + upper) / 2.0,
            "computed_at": "2026-01-01T00:00:00+00:00",
        }
        return strategy, exchange, news_feed, notifier, ledger

    def test_price_below_threshold_activates_halt(self, tmp_path):
        """Price 1.5 band-widths below lower band should set extension_active=True."""
        strategy, _, _, _, _ = self._make_strategy_with_range(
            tmp_path, lower=150.0, upper=200.0, price=75.0
        )
        strategy._update_extension_state(_TEST_SYMBOL, 75.0)
        assert strategy.grids[_TEST_SYMBOL].extension_active is True

    def test_price_at_lower_band_does_not_halt(self, tmp_path):
        """Price exactly at the lower band (ratio=0) should not trigger halt."""
        strategy, _, _, _, _ = self._make_strategy_with_range(
            tmp_path, lower=150.0, upper=200.0, price=150.0
        )
        strategy._update_extension_state(_TEST_SYMBOL, 150.0)
        assert strategy.grids[_TEST_SYMBOL].extension_active is False

    def test_buy_halted_when_extension_active(self, tmp_path):
        """setup_grid should place no buy orders when extension halt is active."""
        strategy, exchange, _, _, _ = self._make_strategy_with_range(
            tmp_path, lower=150.0, upper=200.0, price=75.0
        )
        strategy._update_extension_state(_TEST_SYMBOL, 75.0)
        assert strategy.grids[_TEST_SYMBOL].extension_active is True
        asyncio.run(strategy.setup_grid(_TEST_SYMBOL, lower=150.0, upper=200.0, current_price=75.0))
        assert len(exchange.placed_buys) == 0

    def test_recovery_5_hours_still_halted(self, tmp_path):
        """5 hours above lower band should not yet clear the halt (threshold is 6h)."""
        strategy, _, _, _, _ = self._make_strategy_with_range(
            tmp_path, lower=150.0, upper=200.0, price=160.0
        )
        state = strategy.grids[_TEST_SYMBOL]
        state.extension_active = True
        five_hours_ago = datetime.now(tz=timezone.utc) - timedelta(hours=5)
        state.extension_above_lower_since = five_hours_ago
        strategy._update_extension_state(_TEST_SYMBOL, 160.0)
        assert state.extension_active is True

    def test_recovery_7_hours_clears_halt(self, tmp_path):
        """7 hours continuously above lower band should clear the extension halt."""
        strategy, _, _, _, _ = self._make_strategy_with_range(
            tmp_path, lower=150.0, upper=200.0, price=160.0
        )
        state = strategy.grids[_TEST_SYMBOL]
        state.extension_active = True
        seven_hours_ago = datetime.now(tz=timezone.utc) - timedelta(hours=7)
        state.extension_above_lower_since = seven_hours_ago
        strategy._update_extension_state(_TEST_SYMBOL, 160.0)
        assert state.extension_active is False

    def test_sells_continue_during_extension_halt(self, tmp_path):
        """handle_sell_fill should complete the cycle even when extension halt is active."""
        strategy, exchange, _, _, _ = _make_grid_strategy(tmp_path, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        state = strategy.grids[_TEST_SYMBOL]
        state.extension_active = True
        initial_buys = len(exchange.placed_buys)
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        assert state.completed_cycles == 1
        assert len(exchange.placed_buys) == initial_buys  # no rebuy placed


# ---------------------------------------------------------------------------
# Tests — ledger per-symbol helpers
# ---------------------------------------------------------------------------


class TestLedgerPerSymbol:
    def test_get_trades_by_symbol_filters_correctly(self, tmp_path):
        """get_trades_by_symbol should return only trades for the given symbol."""
        strategy, _, _, _, ledger = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", meta))
        trades = ledger.get_trades_by_symbol(_TEST_SYMBOL, mode="paper")
        assert len(trades) == 1
        other = ledger.get_trades_by_symbol("SOL-USD", mode="paper")
        assert len(other) == 0

    def test_get_grid_cycles_by_symbol_counts_closed_trades(self, tmp_path):
        """get_grid_cycles_by_symbol should count completed (pnl != None) grid trades."""
        strategy, exchange, _, _, ledger = _make_grid_strategy(tmp_path, price=2000.0)
        buy_meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", buy_meta))
        state = strategy.grids[_TEST_SYMBOL]
        sell_id = exchange.placed_sells[0]["order_id"]
        sell_meta = state.active_orders[sell_id]
        asyncio.run(strategy.handle_sell_fill(sell_id, sell_meta))
        cycles = ledger.get_grid_cycles_by_symbol(_TEST_SYMBOL)
        assert len(cycles) == 1

    def test_get_open_positions_by_symbol(self, tmp_path):
        """get_open_positions_by_symbol should return trades with no exit_time."""
        strategy, _, _, _, ledger = _make_grid_strategy(tmp_path, price=2000.0)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.1, "symbol": _TEST_SYMBOL}
        asyncio.run(strategy.handle_buy_fill("BUY-001", meta))
        open_pos = ledger.get_open_positions_by_symbol(_TEST_SYMBOL)
        assert len(open_pos) == 1
