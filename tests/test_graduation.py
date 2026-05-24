"""Tests for src/graduation.py."""

import os
import tempfile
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


def _insert_paper_trades(ledger: Ledger, trades_data: List[Dict]) -> None:
    """Insert a list of paper trades into the ledger."""
    for trade in trades_data:
        trade_id = ledger.insert_trade_open(
            symbol=trade.get("symbol", "BTC-USD"),
            mode="paper",
            entry_time=trade["entry_time"],
            entry_price=trade.get("entry_price", 50000.0),
            entry_order_id=trade.get("entry_order_id", "PAPER-test"),
            size=trade.get("size", 0.01),
            tp_price=trade.get("tp_price", 50200.0),
            sl_price=trade.get("sl_price", 49875.0),
            signal_reasons={},
        )
        ledger.update_trade_close(
            trade_id=trade_id,
            exit_time=trade["exit_time"],
            exit_price=trade.get("exit_price", 50100.0),
            exit_reason=trade.get("exit_reason", "tp"),
            fees_paid=trade.get("fees_paid", 0.5),
            pnl=trade["pnl"],
        )


def _build_graduated_trades(count: int = 100, start_days_ago: int = 31) -> List[Dict]:
    """Build a list of trades that pass all graduation criteria.

    Uses mostly small consistent winners with occasional tiny losses to keep
    max_drawdown well below 5% while satisfying all other thresholds.
    """
    trades = []
    base_time = datetime.now(timezone.utc) - timedelta(days=start_days_ago)
    for i in range(count):
        offset_hours = i * (start_days_ago * 24.0 / count)
        entry_time = base_time + timedelta(hours=offset_hours)
        exit_time = entry_time + timedelta(minutes=5)
        # 80% winners at +5, 20% losers at -1 → win_rate=0.8, PF=20, tiny drawdown
        if i % 5 == 4:
            pnl = -1.0
        else:
            pnl = 5.0
        trades.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "pnl": pnl,
        })
    return trades


class TestGraduationEmptyLedger:
    """Tests for graduation checks against an empty ledger."""

    def test_empty_ledger_not_graduated(self, tmp_path):
        """An empty ledger should not be graduated, and all criteria should fail."""
        ledger = _make_ledger(tmp_path)
        is_graduated, report = check_graduation_metrics(ledger)
        assert is_graduated is False

    def test_empty_ledger_all_criteria_fail(self, tmp_path):
        """Each individual criterion should be marked as not passed for an empty ledger."""
        ledger = _make_ledger(tmp_path)
        is_graduated, report = check_graduation_metrics(ledger)
        criteria = report["criteria"]
        assert criteria["days_elapsed"]["passed"] is False
        assert criteria["trade_count"]["passed"] is False
        assert criteria["sharpe_ratio"]["passed"] is False
        assert criteria["win_rate"]["passed"] is False
        assert criteria["profit_factor"]["passed"] is False


class TestGraduationBarely:
    """Tests for trades that just barely meet or miss graduation thresholds."""

    def test_barely_meeting_all_criteria_graduates(self, tmp_path):
        """Trades that barely satisfy every criterion should produce is_graduated=True."""
        ledger = _make_ledger(tmp_path)
        trades = _build_graduated_trades(count=100, start_days_ago=31)
        _insert_paper_trades(ledger, trades)
        is_graduated, report = check_graduation_metrics(ledger)
        assert is_graduated is True, f"Expected graduation, report={report}"

    def test_only_99_trades_fails_count(self, tmp_path):
        """Exactly 99 completed trades should fail the trade count criterion."""
        ledger = _make_ledger(tmp_path)
        trades = _build_graduated_trades(count=99, start_days_ago=31)
        _insert_paper_trades(ledger, trades)
        is_graduated, report = check_graduation_metrics(ledger)
        count_criterion = report["criteria"]["trade_count"]
        assert count_criterion["passed"] is False, "Expected trade_count to fail with 99 trades"
        assert is_graduated is False

    def test_only_29_days_fails_days_elapsed(self, tmp_path):
        """Trades spanning only 29 days should fail the days_elapsed criterion."""
        ledger = _make_ledger(tmp_path)
        trades = _build_graduated_trades(count=100, start_days_ago=29)
        _insert_paper_trades(ledger, trades)
        is_graduated, report = check_graduation_metrics(ledger)
        days_criterion = report["criteria"]["days_elapsed"]
        assert days_criterion["passed"] is False, "Expected days_elapsed to fail with only 29 days"
        assert is_graduated is False

    def test_report_contains_current_values(self, tmp_path):
        """The report dict should include the actual metric values, not just pass/fail."""
        ledger = _make_ledger(tmp_path)
        trades = _build_graduated_trades(count=100, start_days_ago=31)
        _insert_paper_trades(ledger, trades)
        is_graduated, report = check_graduation_metrics(ledger)
        for criterion_name, criterion_data in report["criteria"].items():
            assert "current_value" in criterion_data, f"Missing current_value for {criterion_name}"
            assert "threshold" in criterion_data, f"Missing threshold for {criterion_name}"
            assert "passed" in criterion_data, f"Missing passed for {criterion_name}"
