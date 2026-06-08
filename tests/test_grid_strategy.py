"""Tests for the regime-gated mean-reversion engine in src/grid_strategy.py."""

import asyncio
import uuid
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List

import pandas as pd
import pytest

from src.config import Config
from src.config import DCAConfig
from src.config import GridConfig
from src.config import StrategyConfig
from src.config import StrategyRiskConfig
from src.config import SymbolAllocationConfig
from src.grid_strategy import GridStrategy
from src.grid_strategy import SymbolPositionState
from src.ledger import Ledger
from src.regime_detector import MarketRegime
from src.risk import PortfolioRiskManager

_TEST_SYMBOL = "ETH-USD"
_NOW = datetime(2026, 6, 8, 12, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Config + stubs
# ---------------------------------------------------------------------------


def _make_config() -> Config:
    """Build a paper Config with a single-symbol mean-reversion universe."""
    config = Config(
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
    config.strategy = StrategyConfig(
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
        ),
        risk=StrategyRiskConfig(
            total_drawdown_halt_pct=0.20,
            max_grid_buys_per_day=30,
            per_ticker_exposure_cap_pct=0.80,
        ),
    )
    return config


class MockExchange:
    """Exchange stub with a fixed candle window, balances, and simulated fills."""

    def __init__(self, candles: List[Dict], balances: Dict[str, float] = None) -> None:
        self._candles = candles
        if balances is None:
            balances = {"USD": 10000.0}
        self.balances = balances
        self.placed_buys: List[Dict] = []
        self.placed_sells: List[Dict] = []
        self.placed_stops: List[Dict] = []
        self.cancelled: List[str] = []
        self._orders: Dict[str, Dict] = {}

    def get_recent_candles(self, symbol: str, granularity_seconds: int, limit: int) -> pd.DataFrame:
        return pd.DataFrame(self._candles)

    def get_latest_price(self, symbol: str) -> float:
        return float(self._candles[-1]["close"])

    def get_balance(self, currency: str) -> float:
        return float(self.balances.get(currency, 0.0))

    def place_limit_buy(self, symbol, base_size, limit_price, post_only=True) -> str:
        order_id = "BUY-" + str(uuid.uuid4())[:8]
        self._orders[order_id] = {
            "status": "open",
            "side": "buy",
            "symbol": symbol,
            "filled_size": base_size,
            "average_filled_price": limit_price,
            "fee": limit_price * base_size * 0.004,
        }
        self.placed_buys.append(
            {"order_id": order_id, "price": limit_price, "size": base_size, "post_only": post_only}
        )
        return order_id

    def place_limit_sell(self, symbol, base_size, limit_price, post_only=True) -> str:
        order_id = "SELL-" + str(uuid.uuid4())[:8]
        self._orders[order_id] = {
            "status": "open",
            "side": "sell",
            "symbol": symbol,
            "filled_size": base_size,
            "average_filled_price": limit_price,
            "fee": limit_price * base_size * 0.004,
        }
        self.placed_sells.append(
            {"order_id": order_id, "price": limit_price, "size": base_size, "post_only": post_only}
        )
        return order_id

    def place_stop_limit_sell(self, symbol, base_size, stop_price, limit_price) -> str:
        order_id = "STOP-" + str(uuid.uuid4())[:8]
        self._orders[order_id] = {
            "status": "open",
            "side": "sell",
            "symbol": symbol,
            "filled_size": base_size,
            "average_filled_price": limit_price,
            "fee": limit_price * base_size * 0.006,
        }
        self.placed_stops.append({"order_id": order_id, "stop": stop_price, "size": base_size})
        return order_id

    def get_order(self, order_id: str) -> Dict:
        if order_id not in self._orders:
            raise KeyError(order_id)
        return self._orders[order_id]

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        self._orders.pop(order_id, None)
        return True

    def simulate_fill(self, order_id: str) -> None:
        if order_id in self._orders:
            self._orders[order_id]["status"] = "filled"


class FakeNewsFeed:
    def get_sentiment_score(self, symbol, lookback_minutes=60):
        return 0.0

    def has_high_impact_news(self, symbol, lookback_minutes=60):
        return False


class FakeNotifier:
    def __init__(self) -> None:
        self.messages: List[str] = []

    async def notify_info(self, msg):
        self.messages.append(("info", msg))

    async def notify_trade_open(self, data):
        self.messages.append(("open", data))

    async def notify_trade_close(self, data):
        self.messages.append(("close", data))

    async def notify_daily_summary(self, summary_date, metrics):
        self.messages.append(("summary", summary_date))


# ---------------------------------------------------------------------------
# Candle builders
# ---------------------------------------------------------------------------


def _dip_candles() -> List[Dict]:
    """Flat at 100 for 39 bars, then a sharp drop to 90 (below band, RSI ~ 0)."""
    candles: List[Dict] = []
    base_time = 1700000000
    for i in range(39):
        candles.append(
            {"time": base_time + i * 3600, "open": 100.0, "high": 100.2,
             "low": 99.8, "close": 100.0, "volume": 100.0}
        )
    candles.append(
        {"time": base_time + 39 * 3600, "open": 100.0, "high": 100.2,
         "low": 89.8, "close": 90.0, "volume": 100.0}
    )
    return candles


def _series(candles: List[Dict]):
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    return highs, lows, closes


def _make_strategy(tmp_path, candles=None, balances=None):
    if candles is None:
        candles = _dip_candles()
    config = _make_config()
    ledger = Ledger(str(tmp_path / "mr_test.db"))
    exchange = MockExchange(candles, balances=balances)
    news_feed = FakeNewsFeed()
    notifier = FakeNotifier()
    portfolio_risk = PortfolioRiskManager.from_config(config.strategy.portfolio_risk)
    strategy = GridStrategy(config, exchange, news_feed, ledger, notifier, portfolio_risk)
    return strategy, exchange, ledger, notifier


def _open_one_position(strategy, exchange):
    """Drive entry → fill → open and return the resulting position dict."""
    strategy.states[_TEST_SYMBOL].current_regime = MarketRegime.RANGE
    highs, lows, closes = _series(exchange._candles)
    asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))
    buy_id = exchange.placed_buys[-1]["order_id"]
    exchange.simulate_fill(buy_id)
    asyncio.run(strategy._manage_pending_entries(_TEST_SYMBOL, _NOW))
    return strategy.states[_TEST_SYMBOL].open_positions[0]


# ---------------------------------------------------------------------------
# Entry gating
# ---------------------------------------------------------------------------


class TestEntry:
    def test_entry_in_range_places_maker_buy(self, tmp_path):
        """In RANGE with a valid signal, a post-only maker buy is placed."""
        strategy, exchange, _, _ = _make_strategy(tmp_path)
        strategy.states[_TEST_SYMBOL].current_regime = MarketRegime.RANGE
        highs, lows, closes = _series(exchange._candles)
        asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))
        assert len(exchange.placed_buys) == 1
        assert exchange.placed_buys[0]["post_only"] is True
        assert exchange.placed_buys[0]["price"] <= 90.0

    def test_no_entry_in_trend(self, tmp_path):
        """In TREND no entry is attempted even with a qualifying price/RSI."""
        strategy, exchange, _, _ = _make_strategy(tmp_path)
        strategy.states[_TEST_SYMBOL].current_regime = MarketRegime.TREND
        highs, lows, closes = _series(exchange._candles)
        asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))
        assert len(exchange.placed_buys) == 0

    def test_kelly_sizing_uses_blended_inputs(self, tmp_path):
        """Entry size equals quarter-Kelly of equity / limit price with the seeds."""
        strategy, exchange, _, _ = _make_strategy(tmp_path)
        strategy.states[_TEST_SYMBOL].current_regime = MarketRegime.RANGE
        highs, lows, closes = _series(exchange._candles)
        asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))

        manager = strategy.portfolio_risk
        kelly_fraction = manager.quarter_kelly_fraction(
            manager.seed_win_rate, manager.seed_reward_risk
        )
        expected_size = manager.position_size(10000.0, kelly_fraction, 90.0)
        assert abs(exchange.placed_buys[0]["size"] - expected_size) < 1e-9

    def test_concurrent_cap_blocks_entry(self, tmp_path):
        """With the position cap already reached, no new entry is placed."""
        strategy, exchange, _, _ = _make_strategy(tmp_path)
        state = strategy.states[_TEST_SYMBOL]
        state.current_regime = MarketRegime.RANGE
        cap = strategy.mr_config.max_concurrent_positions
        for _ in range(cap):
            state.open_positions.append({"size": 1.0})
        highs, lows, closes = _series(exchange._candles)
        asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))
        assert len(exchange.placed_buys) == 0


# ---------------------------------------------------------------------------
# Fill → open
# ---------------------------------------------------------------------------


class TestOpen:
    def test_entry_fill_opens_position_with_tp_and_stop(self, tmp_path):
        """A filled entry creates an open position with a TP and an ATR stop."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        position = _open_one_position(strategy, exchange)
        assert len(strategy.states[_TEST_SYMBOL].open_positions) == 1
        assert len(exchange.placed_sells) == 1
        assert len(exchange.placed_stops) == 1
        assert position["target_price"] > position["entry_price"]
        assert position["stop_price"] < position["entry_price"]

    def test_entry_fill_records_mr_trade(self, tmp_path):
        """The opened position is written to the ledger as a 'mr' trade."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        _open_one_position(strategy, exchange)
        mr_trades = ledger.get_trades_by_strategy("mr", mode="paper")
        assert len(mr_trades) == 1
        assert mr_trades[0]["strategy"] == "mr"


# ---------------------------------------------------------------------------
# Exits
# ---------------------------------------------------------------------------


class TestExits:
    def test_tp_fill_closes_with_profit(self, tmp_path):
        """A filled take-profit closes the position with positive realised PnL."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        position = _open_one_position(strategy, exchange)
        exchange.simulate_fill(position["tp_order_id"])
        asyncio.run(strategy._manage_open_positions(_TEST_SYMBOL, _NOW, is_new_bar=False))

        assert len(strategy.states[_TEST_SYMBOL].open_positions) == 0
        assert strategy.states[_TEST_SYMBOL].realized_pnl > 0.0
        assert position["stop_order_id"] in exchange.cancelled

    def test_stop_fill_closes_with_loss(self, tmp_path):
        """A filled ATR stop closes the position with negative realised PnL."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        position = _open_one_position(strategy, exchange)
        exchange.simulate_fill(position["stop_order_id"])
        asyncio.run(strategy._manage_open_positions(_TEST_SYMBOL, _NOW, is_new_bar=False))

        assert len(strategy.states[_TEST_SYMBOL].open_positions) == 0
        assert strategy.states[_TEST_SYMBOL].realized_pnl < 0.0
        assert position["tp_order_id"] in exchange.cancelled

    def test_time_stop_closes_position(self, tmp_path):
        """Holding past the time stop flattens the position and cancels resting orders."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        position = _open_one_position(strategy, exchange)
        position["bars_held"] = strategy.mr_config.time_stop_bars
        sells_before = len(exchange.placed_sells)

        asyncio.run(strategy._manage_open_positions(_TEST_SYMBOL, _NOW, is_new_bar=False))

        assert len(strategy.states[_TEST_SYMBOL].open_positions) == 0
        assert position["tp_order_id"] in exchange.cancelled
        assert position["stop_order_id"] in exchange.cancelled
        assert len(exchange.placed_sells) == sells_before + 1

    def test_bars_held_increments_on_new_bar(self, tmp_path):
        """A new bar increments bars_held for an open position."""
        strategy, exchange, ledger, _ = _make_strategy(tmp_path)
        position = _open_one_position(strategy, exchange)
        assert position["bars_held"] == 0
        asyncio.run(strategy._manage_open_positions(_TEST_SYMBOL, _NOW, is_new_bar=True))
        assert strategy.states[_TEST_SYMBOL].open_positions[0]["bars_held"] == 1


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


class TestCircuitBreaker:
    def test_breaker_trips_and_blocks_entry(self, tmp_path):
        """Equity 10% below peak trips the breaker, halts entries, and starts cooldown."""
        strategy, exchange, _, _ = _make_strategy(tmp_path, balances={"USD": 9000.0})
        strategy.peak_equity = 10000.0
        strategy.states[_TEST_SYMBOL].current_regime = MarketRegime.RANGE

        strategy._update_peak_and_breaker(_NOW)
        assert strategy.is_halted is True
        assert strategy.portfolio_risk.is_in_cooldown(_NOW) is True

        highs, lows, closes = _series(exchange._candles)
        asyncio.run(strategy._try_enter(_TEST_SYMBOL, _NOW, highs, lows, closes))
        assert len(exchange.placed_buys) == 0


# ---------------------------------------------------------------------------
# State summary
# ---------------------------------------------------------------------------


class TestStrategyState:
    def test_get_strategy_state_structure(self, tmp_path):
        """get_strategy_state exposes totals and a per-symbol breakdown."""
        strategy, _, _, _ = _make_strategy(tmp_path)
        summary = strategy.get_strategy_state()
        assert "open_positions" in summary
        assert "realized_pnl" in summary
        assert "peak_equity" in summary
        assert _TEST_SYMBOL in summary["per_symbol"]
        assert summary["per_symbol"][_TEST_SYMBOL]["regime"] == "uncertain"
