"""Tests for the dca_grid risk wiring: src/risk_guard.py and its use by the
grid/DCA strategies, graduation and run.py."""

import asyncio
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from typing import Dict
from typing import List

import pytest

from src.config import LiveConfig
from src.dca_strategy import DCAStrategy
from src.exchange import CoinbaseExchange
from src.graduation import check_graduation_metrics
from src.grid_strategy import GridStrategy
from src.ledger import Ledger
from src.risk_guard import DcaGridRiskGuard
from tests.test_grid_strategy import FakeNewsFeed
from tests.test_grid_strategy import FakeNotifier
from tests.test_grid_strategy import FakeRangeCalibrator
from tests.test_grid_strategy import RecordingExchange
from tests.test_grid_strategy import _TEST_SYMBOL
from tests.test_grid_strategy import _make_config


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class BalanceExchange(RecordingExchange):
    """RecordingExchange plus balances, so mark-to-market equity can be computed."""

    def __init__(self, price: float = 2000.0, usd: float = 10000.0) -> None:
        super().__init__(price=price)
        self.balances: Dict[str, float] = {"USD": usd}

    def get_balance(self, currency: str) -> float:
        return float(self.balances.get(currency, 0.0))

    def get_ticker_price(self, symbol: str) -> float:
        return self._price

    def market_buy(self, symbol: str, dollar_amount: float):
        return self._price, dollar_amount / self._price, 0.0


class RecordingNotifier(FakeNotifier):
    def __init__(self):
        super().__init__()
        self.circuit_breakers: List[str] = []

    async def notify_circuit_breaker(self, reason):
        self.circuit_breakers.append(reason)


class Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now


_DAY_ONE = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


def _build(tmp_path, mode="paper", usd=10000.0, price=2000.0, max_grid_buys=30,
           max_notional=100.0):
    config = _make_config(mode=mode)
    config.strategy.risk.max_grid_buys_per_day = max_grid_buys
    config.live = LiveConfig(max_notional_usd=max_notional, capital_allocation_pct=1.0)
    ledger = Ledger(str(tmp_path / "guard.db"))
    exchange = BalanceExchange(price=price, usd=usd)
    notifier = RecordingNotifier()
    clock = Clock(_DAY_ONE)
    guard = DcaGridRiskGuard(config, exchange, ledger, notifier, [_TEST_SYMBOL], now_fn=clock)
    calibrator = FakeRangeCalibrator(lower=1500.0, upper=2500.0, mid=2000.0, config=config)
    strategy = GridStrategy(
        config, exchange, FakeNewsFeed(), ledger, notifier, calibrator, risk_guard=guard
    )
    return SimpleNamespace(
        config=config, ledger=ledger, exchange=exchange, notifier=notifier,
        clock=clock, guard=guard, strategy=strategy,
    )


def _setup(env, price=2000.0):
    asyncio.run(
        env.strategy.setup_grid(_TEST_SYMBOL, lower=1500.0, upper=2500.0, current_price=price)
    )


# ---------------------------------------------------------------------------
# Drawdown halt
# ---------------------------------------------------------------------------


class TestDrawdownHalt:
    def test_equity_is_mark_to_market(self, tmp_path):
        env = _build(tmp_path, usd=5000.0, price=2000.0)
        env.exchange.balances["ETH"] = 2.0
        assert env.guard.compute_equity() == pytest.approx(9000.0)

    def test_open_position_loss_trips_halt_and_blocks_buys(self, tmp_path):
        """A mark-to-market loss (no closed trades) must trip the 20% halt."""
        env = _build(tmp_path, usd=0.0, price=2000.0)
        env.exchange.balances["ETH"] = 5.0  # 10,000 of ETH
        env.guard = DcaGridRiskGuard(
            env.config, env.exchange, env.ledger, env.notifier, [_TEST_SYMBOL], now_fn=env.clock
        )
        env.exchange._price = 1500.0  # -25% on the open position
        asyncio.run(env.guard.refresh())
        assert env.guard.halted is True
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is False
        assert "Drawdown halt" in reason
        assert len(env.notifier.circuit_breakers) == 1

    def test_halt_is_latched_after_recovery(self, tmp_path):
        env = _build(tmp_path)
        env.exchange.balances["USD"] = 7000.0
        asyncio.run(env.guard.refresh())
        env.exchange.balances["USD"] = 10000.0
        asyncio.run(env.guard.refresh())
        assert env.guard.halted is True
        assert len(env.notifier.circuit_breakers) == 1

    def test_halt_cancels_resting_buys_and_blocks_setup(self, tmp_path):
        env = _build(tmp_path)
        _setup(env)
        assert len(env.exchange.placed_buys) == 10
        env.exchange.balances["USD"] = 7900.0
        asyncio.run(env.guard.refresh())
        asyncio.run(env.strategy.enforce_risk_blocks())
        assert len(env.exchange.cancelled) == 10
        assert env.strategy.grids[_TEST_SYMBOL].buy_orders == {}
        placed_before = len(env.exchange.placed_buys)
        _setup(env)
        assert len(env.exchange.placed_buys) == placed_before

    def test_small_drawdown_does_not_halt(self, tmp_path):
        env = _build(tmp_path)
        env.exchange.balances["USD"] = 8100.0
        asyncio.run(env.guard.refresh())
        assert env.guard.halted is False
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is True

    def test_dca_buy_blocked_by_halt(self, tmp_path):
        env = _build(tmp_path)
        env.exchange.balances["USD"] = 7000.0
        asyncio.run(env.guard.refresh())
        dca = DCAStrategy(
            env.config, env.exchange, FakeNewsFeed(), env.ledger, env.notifier,
            risk_guard=env.guard,
        )
        asyncio.run(dca._execute_buy())
        assert dca._buy_count == 0


# ---------------------------------------------------------------------------
# Daily grid-buy cap
# ---------------------------------------------------------------------------


class TestDailyGridBuyCap:
    def test_buy_fills_count_toward_cap_and_block(self, tmp_path):
        env = _build(tmp_path, max_grid_buys=2)
        for level in range(2):
            meta = {"side": "buy", "level": level, "price": 1970.0, "size": 0.01,
                    "symbol": _TEST_SYMBOL}
            asyncio.run(env.strategy.handle_buy_fill(f"B{level}", meta))
        assert env.guard.risk_manager.grid_buys_today == 2
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is False
        assert "Max grid buys" in reason

    def test_cap_cancels_resting_buys_then_resets_at_utc_rollover(self, tmp_path):
        env = _build(tmp_path, max_grid_buys=1)
        _setup(env)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.01, "symbol": _TEST_SYMBOL}
        asyncio.run(env.strategy.handle_buy_fill("B0", meta))
        asyncio.run(env.strategy.enforce_risk_blocks())
        assert env.strategy.grids[_TEST_SYMBOL].buy_orders == {}

        env.clock.now = _DAY_ONE + timedelta(days=1)
        asyncio.run(env.guard.refresh())
        assert env.guard.risk_manager.grid_buys_today == 0
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is True

    def test_cap_does_not_reset_within_same_day(self, tmp_path):
        env = _build(tmp_path, max_grid_buys=1)
        env.guard.record_grid_buy_fill()
        env.clock.now = _DAY_ONE + timedelta(hours=11)
        asyncio.run(env.guard.refresh())
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is False

    def test_rebuy_after_sell_blocked_when_cap_reached(self, tmp_path):
        env = _build(tmp_path, max_grid_buys=1)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.01, "symbol": _TEST_SYMBOL}
        asyncio.run(env.strategy.handle_buy_fill("B0", meta))
        buys_before = len(env.exchange.placed_buys)
        state = env.strategy.grids[_TEST_SYMBOL]
        sell_id = env.exchange.placed_sells[0]["order_id"]
        asyncio.run(env.strategy.handle_sell_fill(sell_id, state.active_orders[sell_id]))
        assert len(env.exchange.placed_buys) == buys_before


# ---------------------------------------------------------------------------
# Per-ticker exposure cap
# ---------------------------------------------------------------------------


class TestPerTickerCap:
    def test_holdings_over_cap_block_buy(self, tmp_path):
        env = _build(tmp_path, usd=2000.0, price=2000.0)
        env.exchange.balances["ETH"] = 4.0  # 8,000 = 80% of 10,000 grid capital
        env.guard.compute_equity()
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 10.0)
        assert allowed is False
        assert "Per-ticker cap" in reason

    def test_resting_buys_count_toward_cap(self, tmp_path):
        env = _build(tmp_path)
        _setup(env)  # 10 resting buys x 500 = 5,000
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 2900.0)
        assert allowed is True
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 3100.0)
        assert allowed is False
        assert "Per-ticker cap" in reason


# ---------------------------------------------------------------------------
# Live sizing and notional cap
# ---------------------------------------------------------------------------


class TestLiveNotionalCap:
    def test_live_grid_capital_from_real_balance_capped(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=5000.0, max_notional=100.0)
        assert env.guard.grid_capital() == pytest.approx(100.0)

    def test_live_grid_capital_uses_real_balance_below_cap(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=60.0, max_notional=100.0)
        assert env.guard.grid_capital() == pytest.approx(60.0)

    def test_live_setup_sizes_orders_from_capped_capital(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=5000.0, max_notional=100.0)
        _setup(env)
        assert len(env.exchange.placed_buys) > 0
        for buy in env.exchange.placed_buys:
            notional = buy["price"] * buy["size"]
            assert notional <= 100.0 / 20 + 1e-6
        resting_total = sum(env.strategy.get_resting_buy_notional().values())
        assert resting_total <= 100.0

    def test_live_buy_over_notional_cap_blocked(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=5000.0, price=2000.0, max_notional=100.0)
        env.exchange.balances["ETH"] = 0.03  # 60 USD already deployed
        env.guard.compute_equity()
        # is_grid=False isolates the notional cap from the per-ticker cap.
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 30.0, is_grid=False)
        assert allowed is True
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 50.0, is_grid=False)
        assert allowed is False
        assert "max_notional_usd" in reason

    def test_live_dca_buy_over_notional_cap_blocked(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=5000.0, max_notional=100.0)
        allowed, reason = env.guard.check_buy("BTC-USD", 150.0, is_grid=False)
        assert allowed is False
        assert "max_notional_usd" in reason

    def test_paper_mode_has_no_notional_cap(self, tmp_path):
        env = _build(tmp_path, mode="paper", max_notional=100.0)
        allowed, _ = env.guard.check_buy(_TEST_SYMBOL, 500.0)
        assert allowed is True

    def test_live_unpriced_holding_blocks_buys(self, tmp_path):
        env = _build(tmp_path, mode="live", usd=5000.0, max_notional=100.0)
        env.exchange.balances["ETH"] = 1.0

        def _boom(symbol):
            raise RuntimeError("no price")

        env.exchange.get_latest_price = _boom
        env.guard.compute_equity()
        allowed, reason = env.guard.check_buy(_TEST_SYMBOL, 1.0)
        assert allowed is False
        assert "cannot be verified" in reason

    def test_grid_refuses_live_without_guard(self, tmp_path):
        config = _make_config(mode="live")
        calibrator = FakeRangeCalibrator(lower=1500.0, upper=2500.0, mid=2000.0, config=config)
        with pytest.raises(ValueError):
            GridStrategy(config, RecordingExchange(), FakeNewsFeed(),
                         Ledger(str(tmp_path / "x.db")), FakeNotifier(), calibrator)


# ---------------------------------------------------------------------------
# Daily equity snapshots + graduation
# ---------------------------------------------------------------------------


def _daily_rows(ledger: Ledger) -> List[Dict]:
    conn = ledger._get_connection()
    rows = conn.execute("SELECT * FROM daily_equity ORDER BY date").fetchall()
    conn.close()
    return [dict(row) for row in rows]


class TestDailyEquitySnapshots:
    def test_refresh_records_mark_to_market_snapshot(self, tmp_path):
        env = _build(tmp_path, usd=5000.0, price=2000.0)
        env.exchange.balances["ETH"] = 2.0
        asyncio.run(env.guard.refresh())
        rows = _daily_rows(env.ledger)
        assert len(rows) == 1
        assert rows[0]["date"] == _DAY_ONE.date().isoformat()
        assert rows[0]["mode"] == "paper"
        assert rows[0]["ending_equity"] == pytest.approx(9000.0)

    def test_rollover_closes_previous_day_and_opens_new(self, tmp_path):
        env = _build(tmp_path)
        asyncio.run(env.guard.refresh())
        env.exchange.balances["USD"] = 9500.0
        env.clock.now = _DAY_ONE + timedelta(days=1)
        asyncio.run(env.guard.refresh())
        rows = _daily_rows(env.ledger)
        assert [r["date"] for r in rows] == [
            _DAY_ONE.date().isoformat(),
            (_DAY_ONE + timedelta(days=1)).date().isoformat(),
        ]
        assert rows[1]["starting_equity"] == pytest.approx(9500.0)

    def test_cycle_pnl_recorded_in_snapshot(self, tmp_path):
        env = _build(tmp_path)
        env.guard.record_cycle_pnl(1.25)
        asyncio.run(env.guard.refresh())
        rows = _daily_rows(env.ledger)
        assert rows[0]["realized_pnl"] == pytest.approx(1.25)
        assert rows[0]["trade_count"] == 1

    def test_graduation_single_drawdown_uses_grid_snapshots(self, tmp_path):
        """Snapshots written by the guard make max_single_drawdown a real check."""
        env = _build(tmp_path)
        asyncio.run(env.guard.refresh())
        env.exchange.balances["USD"] = 7000.0
        env.clock.now = _DAY_ONE + timedelta(days=1)
        asyncio.run(env.guard.refresh())
        _, report = check_graduation_metrics(env.ledger, dca_enabled=False)
        single = report["criteria"]["max_single_drawdown"]
        assert single["current_value"] == pytest.approx(0.30)
        assert single["passed"] is False


class TestGraduationUnrealizedPnl:
    def _insert_open(self, ledger, entry_price, size):
        ledger.insert_trade_open(
            symbol=_TEST_SYMBOL, mode="paper",
            entry_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_price=entry_price, entry_order_id="OPEN-1", size=size,
            tp_price=0.0, sl_price=0.0, signal_reasons={}, strategy="grid", grid_level=0,
        )

    def _insert_closed(self, ledger, pnl):
        trade_id = ledger.insert_trade_open(
            symbol=_TEST_SYMBOL, mode="paper",
            entry_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_price=2000.0, entry_order_id="CLOSED-1", size=0.1,
            tp_price=0.0, sl_price=0.0, signal_reasons={}, strategy="grid", grid_level=0,
        )
        ledger.update_trade_close(
            trade_id=trade_id, exit_time=datetime(2026, 1, 2, tzinfo=timezone.utc),
            exit_price=2030.0, exit_reason="grid_sell", fees_paid=0.0, pnl=pnl,
        )

    def test_underwater_open_position_fails_return(self, tmp_path):
        ledger = Ledger(str(tmp_path / "g.db"))
        self._insert_closed(ledger, pnl=5.0)
        self._insert_open(ledger, entry_price=2000.0, size=1.0)
        _, report = check_graduation_metrics(
            ledger, dca_enabled=False, price_fn=lambda s: 1900.0
        )
        criterion = report["criteria"]["total_return"]
        assert criterion["unrealized_pnl"] == pytest.approx(-100.0)
        assert criterion["current_value"] == pytest.approx(-95.0)
        assert criterion["passed"] is False

    def test_profitable_open_position_counts(self, tmp_path):
        ledger = Ledger(str(tmp_path / "g.db"))
        self._insert_closed(ledger, pnl=5.0)
        self._insert_open(ledger, entry_price=2000.0, size=1.0)
        _, report = check_graduation_metrics(
            ledger, dca_enabled=False, price_fn=lambda s: 2010.0
        )
        assert report["criteria"]["total_return"]["current_value"] == pytest.approx(15.0)
        assert report["criteria"]["total_return"]["passed"] is True

    def test_missing_price_fails_closed(self, tmp_path):
        ledger = Ledger(str(tmp_path / "g.db"))
        self._insert_closed(ledger, pnl=5.0)
        self._insert_open(ledger, entry_price=2000.0, size=1.0)

        def _boom(symbol):
            raise RuntimeError("offline")

        _, report = check_graduation_metrics(ledger, dca_enabled=False, price_fn=_boom)
        assert report["criteria"]["total_return"]["passed"] is False
        assert "FAILS CLOSED" in report["criteria"]["total_return"]["note"]


# ---------------------------------------------------------------------------
# Shutdown cancellation
# ---------------------------------------------------------------------------


class TestShutdownCancel:
    def test_cancel_all_resting_orders(self, tmp_path):
        env = _build(tmp_path)
        _setup(env)
        meta = {"side": "buy", "level": 0, "price": 1970.0, "size": 0.01, "symbol": _TEST_SYMBOL}
        asyncio.run(env.strategy.handle_buy_fill("B0", meta))
        resting = sum(len(s.active_orders) for s in env.strategy.grids.values())
        assert resting == 11
        left = env.strategy.cancel_all_resting_orders()
        assert left == []
        assert len(env.exchange.cancelled) == 11

    def test_unsupported_cancel_lists_orders(self, tmp_path):
        env = _build(tmp_path)
        _setup(env)
        env.strategy.exchange = SimpleNamespace()  # no cancel_order
        left = env.strategy.cancel_all_resting_orders()
        assert len(left) == 10
        assert "buy" in left[0]

    def test_failed_cancel_is_reported(self, tmp_path):
        env = _build(tmp_path)
        _setup(env)

        def _refuse(order_id):
            return False

        env.exchange.cancel_order = _refuse
        left = env.strategy.cancel_all_resting_orders()
        assert len(left) == 10


# ---------------------------------------------------------------------------
# Live confirmation flag
# ---------------------------------------------------------------------------


class TestLiveConfirmation:
    def test_live_without_flag_exits(self):
        import run
        with pytest.raises(SystemExit) as exc_info:
            run.require_live_risk_acknowledgement("live", False, environ={})
        assert exc_info.value.code == 2

    def test_live_with_flag_passes(self):
        import run
        run.require_live_risk_acknowledgement("live", True, environ={})

    def test_live_with_env_passes(self):
        import run
        run.require_live_risk_acknowledgement(
            "live", False, environ={"I_UNDERSTAND_LIVE_RISK": "yes"}
        )

    def test_live_with_wrong_env_value_exits(self):
        import run
        with pytest.raises(SystemExit):
            run.require_live_risk_acknowledgement(
                "live", False, environ={"I_UNDERSTAND_LIVE_RISK": "1"}
            )

    def test_paper_needs_no_flag(self):
        import run
        run.require_live_risk_acknowledgement("paper", False, environ={})


# ---------------------------------------------------------------------------
# Coinbase wrapper helpers used by the guard
# ---------------------------------------------------------------------------


class TestCoinbaseWrapper:
    def _exchange(self, client):
        exchange = CoinbaseExchange.__new__(CoinbaseExchange)
        exchange._client = client
        return exchange

    def test_get_order_status_is_lowercased(self):
        order = SimpleNamespace(status="FILLED", filled_size="1", average_filled_price="2",
                                total_fees="0.1")
        client = SimpleNamespace(get_order=lambda order_id: SimpleNamespace(order=order))
        assert self._exchange(client).get_order("X")["status"] == "filled"

    def test_total_balances_include_hold(self):
        accounts = [
            SimpleNamespace(currency="USD", available_balance=SimpleNamespace(value="10"),
                            hold=SimpleNamespace(value="90")),
            SimpleNamespace(currency="SOL", available_balance=SimpleNamespace(value="1"),
                            hold=None),
        ]
        client = SimpleNamespace(get_accounts=lambda: SimpleNamespace(accounts=accounts))
        balances = self._exchange(client).get_total_balances()
        assert balances["USD"] == pytest.approx(100.0)
        assert balances["SOL"] == pytest.approx(1.0)
