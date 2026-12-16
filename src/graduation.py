"""Graduation gate — blocks live trading until paper-trading criteria are met.

The criteria were changed from the original scalping metrics (win rate, Sharpe,
profit factor) to DCA+Grid specific metrics that reflect the long-duration,
low-turnover nature of those strategies.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from src.ledger import Ledger
from src.metrics import current_drawdown_from_peak
from src.metrics import grid_cycle_count
from src.metrics import max_drawdown
from src.metrics import total_return


DAYS_ELAPSED_THRESHOLD = 30
GRID_CYCLES_THRESHOLD = 50
DCA_BUYS_THRESHOLD = 100
MAX_DRAWDOWN_THRESHOLD = 0.15
MAX_SINGLE_DRAWDOWN_THRESHOLD = 0.25
MIN_TOTAL_RETURN = 0.0
CALIBRATION_SUCCESS_RATE_THRESHOLD = 0.95

GRADUATION_METRICS_PATH = Path(__file__).parent.parent / "data" / "graduation_metrics.json"


def check_graduation_metrics(
    ledger: Ledger,
    dca_enabled: bool = True,
    price_fn: Optional[Callable[[str], float]] = None,
) -> Tuple[bool, Dict]:
    """Evaluate paper-trading history against live-trading graduation thresholds.

    Criteria (all must pass):
    - At least 30 days of paper trading
    - At least 50 completed grid round trips (buy + sell both filled)
    - At least 100 DCA buys executed (omitted when dca_enabled=False)
    - Max drawdown < 15%
    - No single drawdown event > 25%
    - Total return after fees > 0%, counting unrealized PnL of open paper
      positions marked to market via price_fn
    - News-feed health (not tracked in ledger — marked as manual check)

    The result is written to data/graduation_metrics.json on every call.

    Args:
        ledger: Ledger instance to pull paper trades from.
        dca_enabled: When False the DCA-buys criterion is dropped entirely.
            Pass config.strategy.dca.enabled from the caller.
        price_fn: Callable returning the current price of a symbol.  Used to mark
            open paper positions to market.  If there are open positions and a
            price cannot be obtained (no price_fn, or it raises), the return
            check fails closed.

    Returns:
        Tuple of (is_graduated, report_dict).
        is_graduated is True only if ALL tracked criteria pass.
        report_dict contains each criterion with current_value, threshold, passed.
    """
    paper_trades = ledger.get_all_trades(mode="paper")
    completed_trades = [t for t in paper_trades if t.get("pnl") is not None]
    dca_trades = [t for t in paper_trades if t.get("strategy") == "dca"]

    days_elapsed = _compute_days_elapsed(paper_trades)
    completed_cycles = grid_cycle_count(completed_trades)
    dca_buy_count = len(dca_trades)
    current_max_drawdown = max_drawdown(completed_trades)
    max_single_dd = _compute_max_single_drawdown(ledger)
    realized_return = total_return(completed_trades)
    open_trades = [
        t for t in paper_trades
        if t.get("pnl") is None and t.get("exit_time") is None
    ]
    unrealized_pnl, unpriced_symbols = _compute_unrealized_pnl(open_trades, price_fn)
    net_return = realized_return + unrealized_pnl

    days_passed = days_elapsed >= DAYS_ELAPSED_THRESHOLD
    cycles_passed = completed_cycles >= GRID_CYCLES_THRESHOLD
    dca_passed = dca_buy_count >= DCA_BUYS_THRESHOLD
    drawdown_passed = current_max_drawdown <= MAX_DRAWDOWN_THRESHOLD
    single_dd_passed = max_single_dd <= MAX_SINGLE_DRAWDOWN_THRESHOLD
    return_passed = net_return >= MIN_TOTAL_RETURN and len(unpriced_symbols) == 0

    calib_symbols = ledger.get_calibration_symbols_with_data(days=DAYS_ELAPSED_THRESHOLD)
    calib_per_symbol: Dict = {}
    calib_passed = True
    for sym in calib_symbols:
        rate: Optional[float] = ledger.get_calibration_success_rate(
            sym, days=DAYS_ELAPSED_THRESHOLD
        )
        if rate is None:
            calib_per_symbol[sym] = {"rate": "no_data", "passed": True}
        else:
            sym_passed = rate >= CALIBRATION_SUCCESS_RATE_THRESHOLD
            calib_per_symbol[sym] = {"rate": round(rate, 4), "passed": sym_passed}
            if not sym_passed:
                calib_passed = False

    if dca_enabled:
        is_graduated = (
            days_passed
            and cycles_passed
            and dca_passed
            and drawdown_passed
            and single_dd_passed
            and return_passed
            and calib_passed
        )
    else:
        is_graduated = (
            days_passed
            and cycles_passed
            and drawdown_passed
            and single_dd_passed
            and return_passed
            and calib_passed
        )

    per_symbol_cycles: Dict[str, int] = {}
    grid_paper_trades = [t for t in paper_trades if t.get("strategy") == "grid"]
    for t in grid_paper_trades:
        if t.get("pnl") is not None:
            sym = t.get("symbol", "unknown")
            per_symbol_cycles[sym] = per_symbol_cycles.get(sym, 0) + 1

    cycles_note = "Buy+sell pairs that both filled"
    if per_symbol_cycles:
        breakdown = " / ".join(
            f"{sym} {cnt}" for sym, cnt in sorted(per_symbol_cycles.items())
        )
        cycles_note = f"Buy+sell pairs that both filled — {breakdown}"

    criteria: Dict = {
        "days_elapsed": {
            "current_value": days_elapsed,
            "threshold": DAYS_ELAPSED_THRESHOLD,
            "passed": days_passed,
            "note": "Days between first and last paper trade",
        },
        "grid_cycles": {
            "current_value": completed_cycles,
            "threshold": GRID_CYCLES_THRESHOLD,
            "passed": cycles_passed,
            "note": cycles_note,
            "per_symbol": per_symbol_cycles,
        },
    }

    if dca_enabled:
        criteria["dca_buys"] = {
            "current_value": dca_buy_count,
            "threshold": DCA_BUYS_THRESHOLD,
            "passed": dca_passed,
            "note": "Total DCA buys executed",
        }

    criteria["max_drawdown"] = {
        "current_value": round(current_max_drawdown, 4),
        "threshold": MAX_DRAWDOWN_THRESHOLD,
        "passed": drawdown_passed,
        "note": "Fraction — must stay below 15%",
    }
    criteria["max_single_drawdown"] = {
        "current_value": round(max_single_dd, 4),
        "threshold": MAX_SINGLE_DRAWDOWN_THRESHOLD,
        "passed": single_dd_passed,
        "note": "Worst single drawdown event — must stay below 25%",
    }
    return_note = (
        "Realized PnL after fees plus unrealized PnL of open positions at current "
        "prices — break-even or better qualifies"
    )
    if len(unpriced_symbols) > 0:
        return_note = (
            "FAILS CLOSED — no current price for open positions in "
            f"{', '.join(unpriced_symbols)}, so unrealized PnL cannot be counted"
        )
    criteria["total_return"] = {
        "current_value": round(net_return, 4),
        "threshold": MIN_TOTAL_RETURN,
        "passed": return_passed,
        "realized_pnl": round(realized_return, 4),
        "unrealized_pnl": round(unrealized_pnl, 4),
        "open_positions": len(open_trades),
        "note": return_note,
    }
    criteria["calibration_health"] = {
        "current_value": calib_per_symbol,
        "threshold": CALIBRATION_SUCCESS_RATE_THRESHOLD,
        "passed": calib_passed,
        "note": "Per-symbol BB calibration success rate must exceed 95% over 30 days",
        "per_symbol": calib_per_symbol,
    }
    criteria["news_feed_health"] = {
        "current_value": "not_tracked",
        "threshold": "95% uptime",
        "passed": True,
        "note": "Manual check required — ledger does not log uptime",
    }

    report = {
        "is_graduated": is_graduated,
        "criteria": criteria,
    }

    GRADUATION_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GRADUATION_METRICS_PATH, "w") as metrics_file:
        json.dump(report, metrics_file, indent=2)

    return is_graduated, report


def _compute_unrealized_pnl(
    open_trades: List[Dict],
    price_fn: Optional[Callable[[str], float]],
) -> Tuple[float, List[str]]:
    """Mark open positions to market.

    Args:
        open_trades: Trades with no exit (pnl is None).
        price_fn: Callable returning the current price of a symbol, or None.

    Returns:
        Tuple of (unrealized_pnl, symbols_without_a_price).
    """
    prices: Dict[str, float] = {}
    unpriced: List[str] = []
    unrealized = 0.0
    for trade in open_trades:
        symbol = trade.get("symbol", "unknown")
        entry_price = trade.get("entry_price")
        size = trade.get("size")
        if entry_price is None or size is None:
            continue
        if symbol in unpriced:
            continue
        if symbol not in prices:
            if price_fn is None:
                unpriced.append(symbol)
                continue
            try:
                prices[symbol] = float(price_fn(symbol))
            except Exception:
                unpriced.append(symbol)
                continue
        position_pnl = (prices[symbol] - float(entry_price)) * float(size)
        unrealized = unrealized + position_pnl
    return float(unrealized), unpriced


def _compute_days_elapsed(trades: List[Dict]) -> int:
    """Compute the number of days between the first and last trade (any strategy).

    Args:
        trades: List of trade dicts with 'entry_time' keys.

    Returns:
        Integer days elapsed.  Returns 0 if fewer than 2 trades.
    """
    if len(trades) < 2:
        return 0

    entry_times = []
    for trade in trades:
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


def _compute_max_single_drawdown(ledger: Ledger) -> float:
    """Compute the worst peak-to-trough drawdown from the daily_equity table.

    Iterates daily equity snapshots to find the deepest trough relative to
    the running peak at that point in time.

    Args:
        ledger: Ledger with a populated daily_equity table.

    Returns:
        Worst single drawdown fraction from 0.0 (none) to 1.0 (total loss).
    """
    equity_rows = _get_daily_equity_rows(ledger)
    if len(equity_rows) == 0:
        return 0.0

    # Each row contributes its starting and ending (mark-to-market) equity, so a
    # loss inside a single day is visible even when only one row exists.
    equity_values = []
    for row in equity_rows:
        starting = row.get("starting_equity")
        if starting is not None:
            equity_values.append(float(starting))
        ending = row.get("ending_equity")
        if ending is not None:
            equity_values.append(float(ending))

    peak_val = 0.0
    max_single_dd = 0.0
    for equity in equity_values:
        if equity > peak_val:
            peak_val = equity
        if peak_val > 0.0:
            dd = (peak_val - equity) / peak_val
            if dd > max_single_dd:
                max_single_dd = dd

    return float(max_single_dd)


def _get_daily_equity_rows(ledger: Ledger) -> List[Dict]:
    """Pull daily_equity rows for paper mode, ordered by date.

    Args:
        ledger: Ledger instance.

    Returns:
        List of row dicts ordered by date ascending.
    """
    conn = ledger._get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM daily_equity WHERE mode = 'paper' ORDER BY date"
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]
