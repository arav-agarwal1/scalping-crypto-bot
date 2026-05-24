"""Signal coordinator for DCA + Grid strategy.

Legacy scalping signals are preserved in src/legacy/scalping_signals.py and
re-exported here so existing callers do not need to change their import path.
"""

import logging
import time
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import Optional
from typing import Tuple

from src.legacy.scalping_signals import should_enter_long  # noqa: F401 — re-export for backcompat
from src.legacy.scalping_signals import should_exit_early  # noqa: F401 — re-export for backcompat

logger = logging.getLogger(__name__)

# Number of seconds considered "recently cleared" for sentiment resume logic.
_SECONDS_PER_HOUR = 3600


def should_dca_buy(
    symbol: str,
    news_feed,
    last_pause_time: Optional[datetime],
    pause_threshold: float = -0.3,
    lookback_minutes: int = 60,
    resume_after_clear_hours: int = 4,
) -> Tuple[bool, str]:
    """Decide whether the DCA strategy should execute a scheduled buy.

    A buy is skipped if:
    - Sentiment score < pause_threshold.
    - High-impact news is present within the lookback window.

    A previously paused buy resumes automatically after resume_after_clear_hours
    of consecutive cleared sentiment (tracked by the caller via last_pause_time).

    Args:
        symbol: Trading pair, e.g. 'BTC-USD'.
        news_feed: NewsFeed instance.
        last_pause_time: UTC datetime of the last sentiment-triggered pause, or None.
        pause_threshold: Sentiment score below which DCA is paused (default -0.3).
        lookback_minutes: Window passed to news_feed for sentiment scoring.
        resume_after_clear_hours: Hours of clear sentiment required before resuming.

    Returns:
        (should_buy, reason): True means proceed, False means skip with reason string.
    """
    sentiment_score = news_feed.get_sentiment_score(symbol, lookback_minutes=lookback_minutes)
    sentiment_is_bearish = sentiment_score < pause_threshold
    if sentiment_is_bearish:
        reason = (
            f"DCA paused — bearish sentiment: score={sentiment_score:.3f} "
            f"threshold={pause_threshold}"
        )
        return False, reason

    high_impact_present = news_feed.has_high_impact_news(symbol, lookback_minutes=lookback_minutes)
    if high_impact_present:
        return False, "DCA paused — high-impact news"

    if last_pause_time is not None:
        now_utc = datetime.now(tz=timezone.utc)
        seconds_since_pause = (now_utc - last_pause_time).total_seconds()
        hours_since_pause = seconds_since_pause / _SECONDS_PER_HOUR
        still_within_cooldown = hours_since_pause < resume_after_clear_hours
        if still_within_cooldown:
            reason = (
                f"DCA still resuming — {hours_since_pause:.1f}h since last pause, "
                f"need {resume_after_clear_hours}h clear"
            )
            return False, reason

    return True, "sentiment clear — DCA buy approved"


def should_grid_buy(
    symbol: str,
    news_feed,
    last_pause_time: Optional[datetime],
    pause_threshold: float = -0.3,
    lookback_minutes: int = 60,
    resume_after_clear_hours: int = 4,
) -> Tuple[bool, str]:
    """Decide whether the Grid strategy should place a new BUY order.

    Sell orders are never gated — only new buys (accumulation) are paused on
    bad sentiment.  This creates asymmetric protection: bad news stops
    accumulation but lets distribution (sells) continue.

    Args:
        symbol: Trading pair, e.g. 'ETH-USD'.
        news_feed: NewsFeed instance.
        last_pause_time: UTC datetime of the last sentiment-triggered pause, or None.
        pause_threshold: Sentiment score threshold (default -0.3).
        lookback_minutes: Sentiment lookback window in minutes.
        resume_after_clear_hours: Hours of clear sentiment needed to resume.

    Returns:
        (should_buy, reason): True means place the buy, False means skip with reason.
    """
    sentiment_score = news_feed.get_sentiment_score(symbol, lookback_minutes=lookback_minutes)
    sentiment_is_bearish = sentiment_score < pause_threshold
    if sentiment_is_bearish:
        reason = (
            f"Grid buy paused — bearish sentiment: score={sentiment_score:.3f} "
            f"threshold={pause_threshold}"
        )
        return False, reason

    high_impact_present = news_feed.has_high_impact_news(symbol, lookback_minutes=lookback_minutes)
    if high_impact_present:
        return False, "Grid buy paused — high-impact news"

    if last_pause_time is not None:
        now_utc = datetime.now(tz=timezone.utc)
        seconds_since_pause = (now_utc - last_pause_time).total_seconds()
        hours_since_pause = seconds_since_pause / _SECONDS_PER_HOUR
        still_within_cooldown = hours_since_pause < resume_after_clear_hours
        if still_within_cooldown:
            reason = (
                f"Grid buy still resuming — {hours_since_pause:.1f}h since last pause, "
                f"need {resume_after_clear_hours}h clear"
            )
            return False, reason

    return True, "sentiment clear — grid buy approved"


def should_halt_all(
    equity: float,
    peak_equity: float,
    drawdown_halt_pct: float = 0.20,
) -> Tuple[bool, str]:
    """Check whether the total drawdown circuit breaker should halt all new buys.

    If cumulative unrealized + realized equity is more than drawdown_halt_pct
    below the all-time peak, all new buy orders (DCA and grid) are halted.
    Sell orders continue.

    Args:
        equity: Current total equity (cash + position values).
        peak_equity: All-time peak equity recorded since the session started.
        drawdown_halt_pct: Fraction below peak that triggers the halt (default 0.20).

    Returns:
        (should_halt, reason): True means halt all new buys.
    """
    if peak_equity <= 0.0:
        return False, "no peak equity recorded yet"

    drawdown_from_peak = (peak_equity - equity) / peak_equity
    breaker_tripped = drawdown_from_peak >= drawdown_halt_pct
    if breaker_tripped:
        reason = (
            f"Total drawdown halt: equity={equity:.2f} peak={peak_equity:.2f} "
            f"drawdown={drawdown_from_peak * 100:.1f}% "
            f">= threshold={drawdown_halt_pct * 100:.1f}%"
        )
        return True, reason

    return False, f"drawdown {drawdown_from_peak * 100:.1f}% within limit"
