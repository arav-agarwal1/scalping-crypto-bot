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
