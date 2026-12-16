"""Tests for src/graduation.py — DCA+Grid graduation criteria.

The original scalping criteria (win rate, Sharpe, trade count, profit factor)
were replaced when graduation.py was rewritten for the DCA+Grid strategy.
These tests verify the updated criteria.
"""

from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List

import pytest

from src.graduation import check_graduation_metrics
from src.ledger import Ledger


def _make_ledger(tmp_path) -> Ledger:
    """Create a temporary ledger for testing."""
    db_path = str(tmp_path / "test_trades.db")
    return Ledger(db_path)


def _base_time() -> datetime:
    return datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def _insert_dca_trades(ledger: Ledger, count: int, days_span: int = 35) -> None:
    """Insert `count` DCA buy entries spread across `days_span` days."""
    base = _base_time()
    for i in range(count):
        seconds_offset = int(i * days_span * 86400 / max(count, 1))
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
    """Insert `count` completed grid round trips (buy + sell both filled)."""
    base = _base_time()
    for i in range(count):
        seconds_offset = int(i * days_span * 86400 / max(count, 1))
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


class TestGraduationEmptyLedger:
    """Tests for graduation checks against an empty ledger."""

    def test_empty_ledger_not_graduated(self, tmp_path):
        """An empty ledger should never graduate."""
        ledger = _make_ledger(tmp_path)
        is_graduated, report = check_graduation_metrics(ledger)
        assert is_graduated is False

    def test_empty_ledger_all_criteria_fail(self, tmp_path):
        """Each trackable criterion should be marked failed on an empty ledger."""
        ledger = _make_ledger(tmp_path)
        _, report = check_graduation_metrics(ledger)
        criteria = report["criteria"]
        assert criteria["days_elapsed"]["passed"] is False
        assert criteria["grid_cycles"]["passed"] is False
        assert criteria["dca_buys"]["passed"] is False


class TestGraduationBarely:
    """Tests for trades that just barely meet or miss graduation thresholds."""

    def test_barely_meeting_all_criteria_graduates(self, tmp_path):
        """Exactly meeting every criterion should produce is_graduated=True."""
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=35)
        _insert_grid_cycles(ledger, count=50, days_span=35, pnl_per_cycle=0.5)
        is_graduated, report = check_graduation_metrics(
            ledger, price_fn=lambda symbol: 50000.0
        )
        assert is_graduated is True, f"Expected graduation, report={report}"

    def test_only_99_trades_fails_count(self, tmp_path):
        """Exactly 99 DCA buys should fail the dca_buys criterion."""
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=99, days_span=35)
        _insert_grid_cycles(ledger, count=50, days_span=35, pnl_per_cycle=0.5)
        is_graduated, report = check_graduation_metrics(ledger)
        assert report["criteria"]["dca_buys"]["passed"] is False
        assert is_graduated is False

    def test_only_29_days_fails_days_elapsed(self, tmp_path):
        """Trades spanning only 29 days should fail the days_elapsed criterion."""
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=29)
        _insert_grid_cycles(ledger, count=50, days_span=29, pnl_per_cycle=0.5)
        is_graduated, report = check_graduation_metrics(ledger)
        assert report["criteria"]["days_elapsed"]["passed"] is False
        assert is_graduated is False

    def test_report_contains_current_values(self, tmp_path):
        """Every criterion in the report must include current_value and threshold."""
        ledger = _make_ledger(tmp_path)
        _insert_dca_trades(ledger, count=100, days_span=35)
        _insert_grid_cycles(ledger, count=50, days_span=35)
        _, report = check_graduation_metrics(ledger)
        for criterion_name, criterion_data in report["criteria"].items():
            assert "current_value" in criterion_data, f"Missing current_value for {criterion_name}"
            assert "threshold" in criterion_data, f"Missing threshold for {criterion_name}"
            assert "passed" in criterion_data, f"Missing passed for {criterion_name}"
