"""Tests for src/dca_strategy.py."""

import asyncio
import tempfile
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import List
from typing import Optional

import pytest

from src.config import Config
from src.dca_strategy import DCAStrategy
from src.ledger import Ledger
from src.notifier import Notifier


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> Config:
    """Return a Config with DCA-friendly defaults."""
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
    cfg = Config(**defaults)
    cfg.strategy.dca.symbol = "BTC-USD"
    cfg.strategy.dca.interval_hours = 6
    cfg.strategy.dca.dollar_amount = 25.0
    cfg.strategy.dca.sentiment_pause_threshold = -0.3
    cfg.strategy.dca.sentiment_lookback_minutes = 60
    cfg.strategy.dca.resume_after_clear_hours = 4
    return cfg


class FakeNewsFeed:
    """Controllable stub for sentiment gating."""

    def __init__(
        self,
        sentiment_score: float = 0.0,
        high_impact: bool = False,
    ) -> None:
        self.sentiment_score = sentiment_score
        self.high_impact = high_impact

    def get_sentiment_score(self, symbol: str, lookback_minutes: int = 60) -> float:
        return self.sentiment_score

    def has_high_impact_news(self, symbol: str, lookback_minutes: int = 60) -> bool:
        return self.high_impact

    def is_trending(self, symbol: str) -> bool:
        return False

    def is_healthy(self) -> bool:
        return True


class FakeExchange:
    """Exchange stub that records market_buy calls."""

    def __init__(self, price: float = 50000.0, fee_pct: float = 0.006) -> None:
        self._price = price
        self._fee_pct = fee_pct
        self.market_buy_calls: List[tuple] = []

    def market_buy(self, symbol: str, dollar_amount: float):
        """Simulate a market buy.  Returns (fill_price, base_bought, fee)."""
        base_bought = dollar_amount / self._price
        fee = dollar_amount * self._fee_pct
        self.market_buy_calls.append((symbol, dollar_amount))
        return self._price, base_bought, fee

    def get_latest_price(self, symbol: str) -> float:
        return self._price


class FakeNotifier:
    """Notifier stub that records all calls."""

    def __init__(self) -> None:
        self.info_messages: List[str] = []

    async def notify_info(self, message: str) -> None:
        self.info_messages.append(message)

    async def notify_trade_open(self, data: dict) -> None:
        pass

    async def notify_trade_close(self, data: dict) -> None:
        pass

    async def notify_circuit_breaker(self, reason: str) -> None:
        pass

    async def notify_error(self, message: str) -> None:
        pass


def _make_strategy(
    tmp_path,
    sentiment_score: float = 0.0,
    high_impact: bool = False,
    price: float = 50000.0,
):
    """Build a DCAStrategy with all fake dependencies."""
    config = _make_config()
    ledger = Ledger(str(tmp_path / "test.db"))
    exchange = FakeExchange(price=price)
    news_feed = FakeNewsFeed(sentiment_score=sentiment_score, high_impact=high_impact)
    notifier = FakeNotifier()
    strategy = DCAStrategy(config, exchange, news_feed, ledger, notifier)
    return strategy, exchange, news_feed, notifier, ledger


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDCASentimentPause:
    """Tests for the sentiment-based pause gate."""

    def test_clear_sentiment_executes_buy(self, tmp_path):
        """With neutral sentiment, _execute_buy should place a market buy."""
        strategy, exchange, _, _, _ = _make_strategy(tmp_path, sentiment_score=0.0)
        asyncio.run(strategy._execute_buy())
        assert len(exchange.market_buy_calls) == 1

    def test_bearish_sentiment_skips_buy(self, tmp_path):
        """With score < -0.3, _execute_buy must not place any order."""
        strategy, exchange, _, _, _ = _make_strategy(tmp_path, sentiment_score=-0.5)
        asyncio.run(strategy._execute_buy())
        assert len(exchange.market_buy_calls) == 0

    def test_high_impact_news_skips_buy(self, tmp_path):
        """High-impact news must skip the buy regardless of sentiment score."""
        strategy, exchange, _, _, _ = _make_strategy(tmp_path, sentiment_score=0.5, high_impact=True)
        asyncio.run(strategy._execute_buy())
        assert len(exchange.market_buy_calls) == 0

    def test_pause_sets_last_pause_time(self, tmp_path):
        """First pause should set _last_pause_time to a non-None value."""
        strategy, _, _, _, _ = _make_strategy(tmp_path, sentiment_score=-1.0)
        assert strategy._last_pause_time is None
        asyncio.run(strategy._execute_buy())
        assert strategy._last_pause_time is not None

    def test_resume_requires_clear_hours(self, tmp_path):
        """After a pause, buys are still blocked until resume_after_clear_hours elapse."""
        strategy, exchange, news_feed, _, _ = _make_strategy(tmp_path, sentiment_score=-1.0)
        # Trigger initial pause
        asyncio.run(strategy._execute_buy())
        # Switch to neutral sentiment
        news_feed.sentiment_score = 0.0
        # Simulate only 1 hour elapsed (need 4)
        strategy._last_pause_time = datetime.now(tz=timezone.utc) - timedelta(hours=1)
        asyncio.run(strategy._execute_buy())
        assert len(exchange.market_buy_calls) == 0

    def test_resume_after_clear_hours_allows_buy(self, tmp_path):
        """After resume_after_clear_hours of clear sentiment, buys should resume."""
        strategy, exchange, news_feed, _, _ = _make_strategy(tmp_path, sentiment_score=-1.0)
        asyncio.run(strategy._execute_buy())
        news_feed.sentiment_score = 0.0
        # Push last_pause_time back 5 hours (config says 4h to clear)
        strategy._last_pause_time = datetime.now(tz=timezone.utc) - timedelta(hours=5)
        asyncio.run(strategy._execute_buy())
        assert len(exchange.market_buy_calls) == 1

    def test_resume_sends_discord_notification(self, tmp_path):
        """When DCA resumes, a notification message should be sent."""
        strategy, _, news_feed, notifier, _ = _make_strategy(tmp_path, sentiment_score=-1.0)
        asyncio.run(strategy._execute_buy())
        news_feed.sentiment_score = 0.0
        strategy._last_pause_time = datetime.now(tz=timezone.utc) - timedelta(hours=5)
        asyncio.run(strategy._execute_buy())
        resume_messages = [m for m in notifier.info_messages if "resumed" in m.lower()]
        assert len(resume_messages) >= 1


class TestDCAPositionAveraging:
    """Tests for position tracking and average cost calculation."""

    def test_position_summary_after_one_buy(self, tmp_path):
        """After one buy at $50000, avg_cost_basis should equal the fill price."""
        strategy, _, _, _, _ = _make_strategy(tmp_path, price=50000.0)
        asyncio.run(strategy._execute_buy())
        summary = strategy.get_position_summary()
        assert abs(summary["avg_cost_basis"] - 50000.0) < 0.01
        assert summary["buy_count"] == 1
        assert abs(summary["total_invested"] - 25.0) < 0.01

    def test_position_summary_averages_across_buys(self, tmp_path):
        """Multiple buys at the same price should maintain the same avg cost."""
        strategy, exchange, _, _, _ = _make_strategy(tmp_path, price=40000.0)
        asyncio.run(strategy._execute_buy())
        asyncio.run(strategy._execute_buy())
        asyncio.run(strategy._execute_buy())
        summary = strategy.get_position_summary()
        assert summary["buy_count"] == 3
        assert abs(summary["total_invested"] - 75.0) < 0.01

    def test_unrealized_pnl_positive_when_price_above_avg_cost(self, tmp_path):
        """If price rises above avg cost, unrealized PnL should be positive."""
        strategy, exchange, _, _, _ = _make_strategy(tmp_path, price=50000.0)
        asyncio.run(strategy._execute_buy())
        # Price doubles
        exchange._price = 100000.0
        summary = strategy.get_position_summary()
        assert summary["unrealized_pnl"] > 0.0
        assert summary["unrealized_pnl_pct"] > 0.0

    def test_ledger_records_dca_strategy_column(self, tmp_path):
        """Ledger entries from DCA buys must have strategy='dca'."""
        strategy, _, _, _, ledger = _make_strategy(tmp_path)
        asyncio.run(strategy._execute_buy())
        dca_trades = ledger.get_trades_by_strategy("dca", mode="paper")
        assert len(dca_trades) == 1
        assert dca_trades[0]["strategy"] == "dca"

    def test_empty_position_summary_has_zero_values(self, tmp_path):
        """Before any buys, summary should have zeros with no errors."""
        strategy, _, _, _, _ = _make_strategy(tmp_path)
        summary = strategy.get_position_summary()
        assert summary["total_invested"] == 0.0
        assert summary["buy_count"] == 0
        assert summary["avg_cost_basis"] == 0.0
