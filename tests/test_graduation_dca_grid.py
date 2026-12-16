"""Tests for the new DCA+Grid graduation criteria in src/graduation.py."""

import tempfile
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List

import pytest

from src.graduation import check_graduation_metrics
from src.ledger import Ledger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ledger(tmp_path) -> Ledger:
    db_path = str(tmp_path / "grad_test.db")
    return Ledger(db_path)


def _base_time() -> datetime:
    return datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def _insert_dca_trades(ledger: Ledger, count: int, days_span: int = 35) -> None:
    """Insert `count` DCA buy trades spread across `days_span` days."""
    base = _base_time()
    for i in range(count):
        seconds_offset = int(i * days_span * 86400 / count)
        entry_time = base + timedelta(seconds=seconds_offset)
        ledger.insert_trade_open(
            symbol="BTC-USD",
            mode="paper",
            entry_time=entry_time,
            entry_price=50000.0,
            entry_order_id=f"DCA-{i}",
            size=0.0005,
            tp_price=0.0,
            sl_price=0.0,
            signal_reasons={},
            strategy="dca",
        )


def _insert_grid_cycles(
    ledger: Ledger,
    count: int,
    days_span: int = 35,
    pnl_per_cycle: float = 0.5,
) -> None:
    """Insert `count` completed grid round trips (buy + close with pnl)."""
    base = _base_time()
    for i in range(count):
        seconds_offset = int(i * days_span * 86400 / count)
        entry_time = base + timedelta(seconds=seconds_offset)
        trade_id = ledger.insert_trade_open(
            symbol="ETH-USD",
            mode="paper",
            entry_time=entry_time,
            entry_price=2000.0,
            entry_order_id=f"GRID-{i}",
            size=0.1,
            tp_price=0.0,
            sl_price=0.0,
            signal_reasons={},
            strategy="grid",
            grid_level=i % 10,
        )
        ledger.update_trade_close(
            trade_id=trade_id,
            exit_time=entry_time + timedelta(hours=1),
            exit_price=2030.0,
            exit_reason="grid_sell",
            fees_paid=0.1,
            pnl=pnl_per_cycle,
        )


def _flat_price(symbol: str) -> float:
    """Current price equal to the fixtures' entry prices (zero unrealized PnL)."""
    if symbol == "BTC-USD":
        return 50000.0
    return 2000.0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGraduationCriteriaEmpty:
    """An empty ledger must not graduate."""

    def test_empty_ledger_not_graduated(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        is_graduated, _ = check_graduation_metrics(ledger)
        assert is_graduated is False

    def test_empty_ledger_all_criteria_fail(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _, report = check_graduation_metrics(ledger)
        criteria = report["criteria"]
        assert criteria["days_elapsed"]["passed"] is False
        assert criteria["grid_cycles"]["passed"] is False
        assert criteria["dca_buys"]["passed"] is False


class TestGraduationAllCriteriaMet:
    """With all criteria met the bot should graduate."""

    def test_meeting_all_criteria_graduates(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=35)
        _insert_grid_cycles(ledger, count=50, days_span=35, pnl_per_cycle=0.5)
        is_graduated, report = check_graduation_metrics(ledger, price_fn=_flat_price)
        assert is_graduated is True

    def test_report_has_all_required_criterion_keys(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _, report = check_graduation_metrics(ledger)
        criteria = report["criteria"]
        required = [
            "days_elapsed",
            "grid_cycles",
            "dca_buys",
            "max_drawdown",
            "max_single_drawdown",
            "total_return",
            "news_feed_health",
        ]
        for key in required:
            assert key in criteria, f"Missing criterion: {key}"


class TestGraduationIndividualCriteria:
    """Each criterion in isolation must gate correctly."""

    def test_only_99_dca_buys_fails_count(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=99, days_span=35)
        _insert_grid_cycles(ledger, count=50, days_span=35, pnl_per_cycle=0.5)
        _, report = check_graduation_metrics(ledger)
        assert report["criteria"]["dca_buys"]["passed"] is False

    def test_only_49_grid_cycles_fails_cycles(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=35)
        _insert_grid_cycles(ledger, count=49, days_span=35, pnl_per_cycle=0.5)
        _, report = check_graduation_metrics(ledger)
        assert report["criteria"]["grid_cycles"]["passed"] is False

    def test_only_29_days_fails_days(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=29)
        _insert_grid_cycles(ledger, count=50, days_span=29, pnl_per_cycle=0.5)
        _, report = check_graduation_metrics(ledger)
        assert report["criteria"]["days_elapsed"]["passed"] is False

    def test_negative_total_return_fails_return(self, tmp_path):
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=35)
        # Negative pnl per cycle should fail the return criterion
        _insert_grid_cycles(ledger, count=50, days_span=35, pnl_per_cycle=-1.0)
        _, report = check_graduation_metrics(ledger)
        assert report["criteria"]["total_return"]["passed"] is False

    def test_news_feed_health_always_passes(self, tmp_path):
        """News-feed health cannot be tracked from the ledger — it always passes."""
        ledger = _make_ledger(tmp_path)
        _, report = check_graduation_metrics(ledger)
        assert report["criteria"]["news_feed_health"]["passed"] is True

    def test_report_contains_current_values(self, tmp_path):
        """Report must include current_value for each criterion."""
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=10, days_span=5)
        _, report = check_graduation_metrics(ledger)
        for key, data in report["criteria"].items():
            assert "current_value" in data, f"Missing current_value for {key}"
