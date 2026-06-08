"""Performance metric calculations. Pure functions — each takes a list of trade dicts."""

import math
from datetime import datetime
from typing import Dict
from typing import List
from typing import Optional


def total_return(trades: List[Dict]) -> float:
    """Sum of PnL across all trades.

    Args:
        trades: List of trade dicts, each containing a 'pnl' key.

    Returns:
        Total realized PnL as a float.
    """
    total = 0.0
    for trade in trades:
        pnl_value = trade.get("pnl") or 0.0
        total = total + pnl_value
    return total


def win_rate(trades: List[Dict]) -> float:
    """Fraction of trades that were profitable.

    Args:
        trades: List of trade dicts with 'pnl' key.

    Returns:
        Win rate from 0.0 to 1.0. Returns 0.0 if no trades.
    """
    completed_trades = [t for t in trades if t.get("pnl") is not None]
    total_count = len(completed_trades)
    if total_count == 0:
        return 0.0

    winning_trades = [t for t in completed_trades if t["pnl"] > 0.0]
    win_count = len(winning_trades)
    rate = win_count / total_count
    return float(rate)


def profit_factor(trades: List[Dict]) -> float:
    """Ratio of gross profit to gross loss.

    Args:
        trades: List of trade dicts with 'pnl' key.

    Returns:
        Profit factor. Returns math.inf if there are no losing trades.
        Returns 0.0 if there are no winning trades.
    """
    completed_trades = [t for t in trades if t.get("pnl") is not None]

    if len(completed_trades) == 0:
        return 0.0

    gross_profit = 0.0
    gross_loss = 0.0

    for trade in completed_trades:
        pnl_value = trade["pnl"]
        if pnl_value > 0.0:
            gross_profit = gross_profit + pnl_value
        else:
            gross_loss = gross_loss + abs(pnl_value)

    if gross_loss == 0.0:
        return math.inf
    if gross_profit == 0.0:
        return 0.0

    factor = gross_profit / gross_loss
    return float(factor)


def _build_daily_pnl_series(trades: List[Dict]) -> List[float]:
    """Group completed trades by calendar day and sum PnL per day.

    Args:
        trades: List of trade dicts with 'pnl' and 'exit_time' keys.

    Returns:
        List of daily PnL floats, one per day in sorted order.
    """
    completed_trades = [t for t in trades if t.get("pnl") is not None and t.get("exit_time") is not None]

    daily_pnl: Dict[str, float] = {}
    for trade in completed_trades:
        exit_time_raw = trade["exit_time"]
        if isinstance(exit_time_raw, str):
            exit_datetime = datetime.fromisoformat(exit_time_raw)
        else:
            exit_datetime = exit_time_raw
        day_key = exit_datetime.date().isoformat()
        current_day_pnl = daily_pnl.get(day_key, 0.0)
        daily_pnl[day_key] = current_day_pnl + trade["pnl"]

    sorted_days = sorted(daily_pnl.keys())
    pnl_series = []
    for day in sorted_days:
        pnl_series.append(daily_pnl[day])
    return pnl_series


def sharpe_ratio(trades: List[Dict], periods_per_year: int = 365) -> float:
    """Annualized Sharpe ratio from the daily PnL series.

    Formula: Sharpe = (mean_daily_pnl / std_daily_pnl) * sqrt(periods_per_year).
    Assumes a risk-free rate of zero.

    Args:
        trades: List of trade dicts.
        periods_per_year: Trading days per year for annualization, default 365.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if fewer than 2 daily observations.
    """
    daily_pnl_series = _build_daily_pnl_series(trades)

    if len(daily_pnl_series) < 2:
        return 0.0

    total_sum = sum(daily_pnl_series)
    count = len(daily_pnl_series)
    mean_pnl = total_sum / count

    variance_sum = 0.0
    for daily_pnl in daily_pnl_series:
        diff = daily_pnl - mean_pnl
        variance_sum = variance_sum + diff * diff
    variance = variance_sum / (count - 1)
    std_pnl = math.sqrt(variance)

    if std_pnl == 0.0:
        return 0.0

    sharpe = (mean_pnl / std_pnl) * math.sqrt(periods_per_year)
    return float(sharpe)


def max_drawdown(trades: List[Dict]) -> float:
    """Peak-to-trough drawdown on the cumulative equity curve.

    Drawdown is computed from cumulative PnL, not absolute equity, so it
    measures the worst relative drop in cumulative profits.

    Args:
        trades: List of trade dicts with 'pnl' key.

    Returns:
        Max drawdown as a fraction (0.05 = 5%). Returns 0.0 if no trades.
    """
    completed_trades = [t for t in trades if t.get("pnl") is not None]
    if len(completed_trades) == 0:
        return 0.0

    sorted_trades = sorted(
        completed_trades,
        key=lambda t: t.get("exit_time") or t.get("entry_time") or "",
    )

    cumulative_pnl = 0.0
    peak_value = 0.0
    max_dd = 0.0

    for trade in sorted_trades:
        cumulative_pnl = cumulative_pnl + trade["pnl"]
        if cumulative_pnl > peak_value:
            peak_value = cumulative_pnl
        if peak_value > 0.0:
            drawdown = (peak_value - cumulative_pnl) / peak_value
            if drawdown > max_dd:
                max_dd = drawdown

    return float(max_dd)


def average_trade_duration_minutes(trades: List[Dict]) -> float:
    """Average duration of completed trades in minutes.

    Args:
        trades: List of trade dicts with 'entry_time' and 'exit_time' keys.

    Returns:
        Average duration in minutes. Returns 0.0 if no completed trades.
    """
    completed_trades = [
        t for t in trades
        if t.get("entry_time") is not None and t.get("exit_time") is not None
    ]
    if len(completed_trades) == 0:
        return 0.0

    total_minutes = 0.0
    for trade in completed_trades:
        entry_raw = trade["entry_time"]
        exit_raw = trade["exit_time"]

        if isinstance(entry_raw, str):
            entry_dt = datetime.fromisoformat(entry_raw)
        else:
            entry_dt = entry_raw

        if isinstance(exit_raw, str):
            exit_dt = datetime.fromisoformat(exit_raw)
        else:
            exit_dt = exit_raw

        duration_seconds = (exit_dt - entry_dt).total_seconds()
        duration_minutes = duration_seconds / 60.0
        total_minutes = total_minutes + duration_minutes

    average_minutes = total_minutes / len(completed_trades)
    return float(average_minutes)


def grid_cycle_count(trades: List[Dict]) -> int:
    """Count the number of completed grid round trips (buy + sell both filled).

    A round trip is identified by a trade with strategy='grid' that has both
    an entry_price and an exit_price (pnl is not None).

    Applies to: Grid sub-strategy.

    Args:
        trades: List of trade dicts from the ledger.

    Returns:
        Count of completed grid cycles.
    """
    grid_trades = [t for t in trades if t.get("strategy") == "grid"]
    completed = [t for t in grid_trades if t.get("pnl") is not None]
    return len(completed)


def dca_summary(trades: List[Dict], current_price: float) -> Dict:
    """Compute DCA position summary from the trade ledger.

    Applies to: DCA sub-strategy.

    Args:
        trades: List of trade dicts from the ledger.
        current_price: Current market price of the DCA ticker.

    Returns:
        Dict with keys: total_invested, total_base_bought, avg_cost_basis,
        current_value, unrealized_pnl, unrealized_pnl_pct, buy_count.
    """
    dca_trades = [t for t in trades if t.get("strategy") == "dca"]

    total_invested = 0.0
    total_base_bought = 0.0

    for trade in dca_trades:
        entry_price = trade.get("entry_price") or 0.0
        size = trade.get("size") or 0.0
        cost = entry_price * size
        total_invested = total_invested + cost
        total_base_bought = total_base_bought + size

    if total_base_bought > 0.0:
        avg_cost_basis = total_invested / total_base_bought
    else:
        avg_cost_basis = 0.0

    current_value = total_base_bought * current_price
    unrealized_pnl = current_value - total_invested

    if total_invested > 0.0:
        unrealized_pnl_pct = unrealized_pnl / total_invested
    else:
        unrealized_pnl_pct = 0.0

    return {
        "total_invested": total_invested,
        "total_base_bought": total_base_bought,
        "avg_cost_basis": avg_cost_basis,
        "current_value": current_value,
        "unrealized_pnl": unrealized_pnl,
        "unrealized_pnl_pct": unrealized_pnl_pct,
        "buy_count": len(dca_trades),
    }


def peak_equity(equity_history: List[float]) -> float:
    """Return the maximum equity value seen in the history.

    Applies to: both sub-strategies (used for drawdown computation).

    Args:
        equity_history: List of equity snapshots in chronological order.

    Returns:
        Maximum equity value.  Returns 0.0 if the list is empty.
    """
    if len(equity_history) == 0:
        return 0.0
    return float(max(equity_history))


def current_drawdown_from_peak(equity_history: List[float]) -> float:
    """Compute the current drawdown as a fraction of the peak equity.

    Drawdown = (peak - current) / peak.  Returns 0.0 if peak is zero or
    the history is empty.

    Applies to: both sub-strategies (total-drawdown circuit breaker).

    Args:
        equity_history: List of equity snapshots in chronological order.

    Returns:
        Current drawdown fraction from 0.0 (no drawdown) to 1.0 (total loss).
    """
    if len(equity_history) == 0:
        return 0.0

    peak_val = peak_equity(equity_history)
    if peak_val <= 0.0:
        return 0.0

    current_val = float(equity_history[-1])
    drawdown = (peak_val - current_val) / peak_val
    if drawdown < 0.0:
        drawdown = 0.0
    return float(drawdown)


def realized_pnl(trades: List[Dict]) -> float:
    """Sum of realised PnL across closed trades.

    A trade is realised once it has a non-None 'pnl'.  Distinct from
    unrealized_pnl, which marks open inventory to market.

    Applies to: all strategies.

    Args:
        trades: List of trade dicts.

    Returns:
        Total realised PnL.
    """
    closed_trades = [t for t in trades if t.get("pnl") is not None]
    total = 0.0
    for trade in closed_trades:
        total = total + trade["pnl"]
    return float(total)


def unrealized_pnl(open_trades: List[Dict], current_prices: Dict[str, float]) -> float:
    """Mark-to-market PnL of still-open positions.

    Only trades with no exit_time are counted.  A position whose symbol has no
    entry in current_prices is skipped (cannot be marked).

    Applies to: mean-reversion / grid (held inventory).

    Args:
        open_trades: List of trade dicts; open ones have exit_time == None.
        current_prices: Mapping of symbol to current market price.

    Returns:
        Total unrealised PnL across markable open positions.
    """
    open_positions = [t for t in open_trades if t.get("exit_time") is None]
    total = 0.0
    for trade in open_positions:
        symbol = trade.get("symbol")
        entry_price = trade.get("entry_price") or 0.0
        size = trade.get("size") or 0.0
        current_price = current_prices.get(symbol)
        price_missing = current_price is None
        if price_missing:
            continue
        total = total + (current_price - entry_price) * size
    return float(total)


def time_in_market_pct(
    trades: List[Dict],
    window_start: datetime,
    window_end: datetime,
) -> float:
    """Fraction of the window during which at least one position was open.

    Builds the [entry_time, exit_time] interval of every trade (open trades run
    to window_end), clips each to the window, merges overlaps, and divides the
    covered duration by the window length.  This is the complement of
    time-in-cash.

    Applies to: mean-reversion / grid.

    Args:
        trades: List of trade dicts with entry_time and optional exit_time.
        window_start: Start of the measurement window (UTC).
        window_end: End of the measurement window (UTC).

    Returns:
        Fraction in [0.0, 1.0]; 0.0 when the window has non-positive length.
    """
    total_span_seconds = (window_end - window_start).total_seconds()
    span_is_non_positive = total_span_seconds <= 0.0
    if span_is_non_positive:
        return 0.0

    intervals = _build_holding_intervals(trades, window_start, window_end)
    merged = _merge_intervals(intervals)

    covered_seconds = 0.0
    for interval_start, interval_end in merged:
        covered_seconds = covered_seconds + (interval_end - interval_start).total_seconds()

    fraction = covered_seconds / total_span_seconds
    return float(fraction)


def _parse_time(raw_value) -> Optional[datetime]:
    """Parse an ISO string or datetime into a datetime, or None.

    Args:
        raw_value: A datetime, ISO string, or None.

    Returns:
        A datetime, or None when the input is None.
    """
    if raw_value is None:
        return None
    if isinstance(raw_value, str):
        return datetime.fromisoformat(raw_value)
    return raw_value


def _build_holding_intervals(
    trades: List[Dict],
    window_start: datetime,
    window_end: datetime,
):
    """Build clipped (start, end) holding intervals for trades within a window.

    Args:
        trades: List of trade dicts.
        window_start: Window start (UTC).
        window_end: Window end (UTC).

    Returns:
        List of (start, end) datetime tuples clipped to the window.
    """
    intervals = []
    for trade in trades:
        entry_time = _parse_time(trade.get("entry_time"))
        if entry_time is None:
            continue

        exit_time = _parse_time(trade.get("exit_time"))
        if exit_time is None:
            exit_time = window_end

        clipped_start = max(entry_time, window_start)
        clipped_end = min(exit_time, window_end)

        interval_is_valid = clipped_end > clipped_start
        if interval_is_valid:
            intervals.append((clipped_start, clipped_end))
    return intervals


def _merge_intervals(intervals):
    """Merge overlapping (start, end) datetime intervals.

    Args:
        intervals: List of (start, end) datetime tuples.

    Returns:
        List of merged, non-overlapping (start, end) tuples sorted by start.
    """
    if len(intervals) == 0:
        return []

    sorted_intervals = sorted(intervals, key=lambda pair: pair[0])
    merged = [sorted_intervals[0]]
    for current_start, current_end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        overlaps = current_start <= last_end
        if overlaps:
            new_end = max(last_end, current_end)
            merged[-1] = (last_start, new_end)
        else:
            merged.append((current_start, current_end))
    return merged


def summary(trades: List[Dict]) -> Dict:
    """Compute and return all metrics in one dict.

    Args:
        trades: List of trade dicts.

    Returns:
        Dict with keys: total_return, win_rate, profit_factor, sharpe_ratio,
        max_drawdown, avg_duration_minutes, trade_count, first_trade_time,
        last_trade_time.
    """
    completed_trades = [t for t in trades if t.get("pnl") is not None]

    first_trade_time = None
    last_trade_time = None

    if len(completed_trades) > 0:
        times_with_values = [t.get("entry_time") for t in completed_trades if t.get("entry_time")]
        if times_with_values:
            first_trade_time = min(times_with_values)
            last_trade_time = max(times_with_values)

    result = {
        "total_return": total_return(trades),
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "sharpe_ratio": sharpe_ratio(trades),
        "max_drawdown": max_drawdown(trades),
        "avg_duration_minutes": average_trade_duration_minutes(trades),
        "trade_count": len(completed_trades),
        "first_trade_time": first_trade_time,
        "last_trade_time": last_trade_time,
    }
    return result
