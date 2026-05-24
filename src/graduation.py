"""Checks whether paper-trading metrics qualify the bot to trade live."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict
from typing import Tuple

from src.ledger import Ledger
from src.metrics import max_drawdown
from src.metrics import profit_factor
from src.metrics import sharpe_ratio
from src.metrics import win_rate


DAYS_ELAPSED_THRESHOLD = 30
TRADE_COUNT_THRESHOLD = 100
SHARPE_THRESHOLD = 1.5
MAX_DRAWDOWN_THRESHOLD = 0.05
WIN_RATE_THRESHOLD = 0.45
PROFIT_FACTOR_THRESHOLD = 1.3

GRADUATION_METRICS_PATH = Path(__file__).parent.parent / "data" / "graduation_metrics.json"


def check_graduation_metrics(ledger: Ledger) -> Tuple[bool, Dict]:
    """Evaluate paper-trading history against live-trading graduation thresholds.

    Pulls all paper-mode trades from the ledger and measures:
    - Days elapsed between first and last paper trade
    - Total trade count
    - Sharpe ratio
    - Max drawdown
    - Win rate
    - Profit factor

    The result is written to data/graduation_metrics.json on every call.

    Args:
        ledger: Ledger instance to pull paper trades from.

    Returns:
        Tuple of (is_graduated, report_dict).
        is_graduated is True only if ALL criteria pass.
        report_dict contains each criterion with current_value, threshold, and passed.
    """
    paper_trades = ledger.get_all_trades(mode="paper")
    completed_trades = [t for t in paper_trades if t.get("pnl") is not None]

    days_elapsed = _compute_days_elapsed(completed_trades)
    trade_count = len(completed_trades)
    current_sharpe = sharpe_ratio(completed_trades)
    current_max_drawdown = max_drawdown(completed_trades)
    current_win_rate = win_rate(completed_trades)
    current_profit_factor = profit_factor(completed_trades)

    days_passed = days_elapsed >= DAYS_ELAPSED_THRESHOLD
    count_passed = trade_count >= TRADE_COUNT_THRESHOLD
    sharpe_passed = current_sharpe >= SHARPE_THRESHOLD
    drawdown_passed = current_max_drawdown <= MAX_DRAWDOWN_THRESHOLD
    win_rate_passed = current_win_rate >= WIN_RATE_THRESHOLD
    pf_passed = current_profit_factor >= PROFIT_FACTOR_THRESHOLD

    is_graduated = (
        days_passed
        and count_passed
        and sharpe_passed
        and drawdown_passed
        and win_rate_passed
        and pf_passed
    )

    report = {
        "is_graduated": is_graduated,
        "criteria": {
            "days_elapsed": {
                "current_value": days_elapsed,
                "threshold": DAYS_ELAPSED_THRESHOLD,
                "passed": days_passed,
            },
            "trade_count": {
                "current_value": trade_count,
                "threshold": TRADE_COUNT_THRESHOLD,
                "passed": count_passed,
            },
            "sharpe_ratio": {
                "current_value": round(current_sharpe, 4),
                "threshold": SHARPE_THRESHOLD,
                "passed": sharpe_passed,
            },
            "max_drawdown": {
                "current_value": round(current_max_drawdown, 4),
                "threshold": MAX_DRAWDOWN_THRESHOLD,
                "passed": drawdown_passed,
            },
            "win_rate": {
                "current_value": round(current_win_rate, 4),
                "threshold": WIN_RATE_THRESHOLD,
                "passed": win_rate_passed,
            },
            "profit_factor": {
                "current_value": round(current_profit_factor, 4),
                "threshold": PROFIT_FACTOR_THRESHOLD,
                "passed": pf_passed,
            },
        },
    }

    GRADUATION_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GRADUATION_METRICS_PATH, "w") as metrics_file:
        json.dump(report, metrics_file, indent=2)

    return is_graduated, report


def _compute_days_elapsed(completed_trades: list) -> int:
    """Compute the number of days between the first and last completed trade.

    Args:
        completed_trades: List of trade dicts with 'entry_time' keys.

    Returns:
        Integer days elapsed. Returns 0 if fewer than 2 trades.
    """
    if len(completed_trades) < 2:
        return 0

    entry_times = []
    for trade in completed_trades:
        entry_time_raw = trade.get("entry_time")
        if entry_time_raw is not None:
            if isinstance(entry_time_raw, str):
                entry_times.append(datetime.fromisoformat(entry_time_raw))
            else:
                entry_times.append(entry_time_raw)

    if len(entry_times) < 2:
        return 0

    earliest = min(entry_times)
    latest = max(entry_times)
    delta = latest - earliest
    return delta.days
