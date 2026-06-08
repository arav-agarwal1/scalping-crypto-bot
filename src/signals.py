"""Signal coordinator for DCA + Grid strategy.

Legacy scalping signals are preserved in src/legacy/scalping_signals.py and
re-exported here so existing callers do not need to change their import path.
"""

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np

from src.config import MeanReversionConfig
from src.legacy.scalping_signals import should_enter_long  # noqa: F401 — re-export for backcompat
from src.legacy.scalping_signals import should_exit_early  # noqa: F401 — re-export for backcompat
from src.regime_detector import MarketRegime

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


# ---------------------------------------------------------------------------
# Mean-reversion entry/exit signal
# ---------------------------------------------------------------------------


@dataclass
class MeanReversionSignal:
    """A discrete mean-reversion trading decision.

    Attributes:
        action: One of "buy", "sell", or "hold".
        reason: Human-readable explanation of the decision.
        limit_price: Maker limit price for the order (0.0 when action is "hold").
    """

    action: str
    reason: str
    limit_price: float


def generate_mean_reversion_signal(
    regime: MarketRegime,
    closes: List[float],
    rsi_value: float,
    atr_value: float,
    position: Optional[Dict],
    cfg: MeanReversionConfig,
) -> MeanReversionSignal:
    """Decide the next mean-reversion action for one symbol.

    Long entries fire only in a confirmed RANGE regime when the latest close is
    below the lower Bollinger band and RSI is oversold.  Exits fire when price
    reverts to the middle band, an ATR-based hard stop is hit, or the position
    has been held for the configured number of bars (time stop).

    Args:
        regime: The confirmed MarketRegime for this symbol.
        closes: Close prices on the entry timeframe, oldest to newest.
        rsi_value: The latest RSI value.
        atr_value: The latest Average True Range value.
        position: None when flat; otherwise a dict with 'entry_price' and
            'bars_held' for the open position.
        cfg: Mean-reversion configuration (thresholds, periods, stops).

    Returns:
        A MeanReversionSignal describing the action, reason, and limit price.
    """
    no_closes = len(closes) == 0
    if no_closes:
        return MeanReversionSignal(action="hold", reason="no price data", limit_price=0.0)

    latest_close = float(closes[-1])
    lower_band, middle_band, upper_band = _bollinger_bands(closes, cfg.bb_period, cfg.bb_std)

    is_flat = position is None
    if is_flat:
        return _mean_reversion_entry(regime, latest_close, lower_band, rsi_value, cfg)
    return _mean_reversion_exit(position, latest_close, middle_band, atr_value, cfg)


def _bollinger_bands(
    closes: List[float],
    period: int,
    num_std: float,
) -> Tuple[float, float, float]:
    """Return (lower, middle, upper) Bollinger bands for the latest `period` closes.

    Middle is the SMA; bands are middle +/- num_std * population standard
    deviation.  When there are fewer than `period` closes a degenerate
    zero-width band at the latest close is returned.

    Args:
        closes: Close prices, oldest to newest.
        period: SMA / std window.
        num_std: Standard-deviation multiple for the bands.

    Returns:
        Tuple of (lower_band, middle_band, upper_band).
    """
    enough_data = len(closes) >= period
    if not enough_data:
        latest = float(closes[-1])
        return latest, latest, latest

    window = np.asarray(closes[-period:], dtype=float)
    middle_band = float(np.mean(window))
    band_std = float(np.std(window))
    lower_band = middle_band - num_std * band_std
    upper_band = middle_band + num_std * band_std
    return lower_band, middle_band, upper_band


def _mean_reversion_entry(
    regime: MarketRegime,
    latest_close: float,
    lower_band: float,
    rsi_value: float,
    cfg: MeanReversionConfig,
) -> MeanReversionSignal:
    """Build the entry signal when flat.

    Args:
        regime: Confirmed MarketRegime.
        latest_close: Most recent close price.
        lower_band: Lower Bollinger band.
        rsi_value: Latest RSI value.
        cfg: Mean-reversion configuration.

    Returns:
        A "buy" signal when all entry conditions hold, otherwise "hold".
    """
    regime_is_range = regime == MarketRegime.RANGE
    below_lower_band = latest_close < lower_band
    rsi_oversold = rsi_value < cfg.rsi_entry_threshold
    all_conditions_met = regime_is_range and below_lower_band and rsi_oversold

    if all_conditions_met:
        reason = (
            f"MR entry — RANGE, close={latest_close:.4f} < lower={lower_band:.4f}, "
            f"rsi={rsi_value:.1f} < {cfg.rsi_entry_threshold:.1f}"
        )
        return MeanReversionSignal(action="buy", reason=reason, limit_price=lower_band)

    reason = _entry_block_reason(regime_is_range, below_lower_band, rsi_oversold)
    return MeanReversionSignal(action="hold", reason=reason, limit_price=0.0)


def _entry_block_reason(
    regime_is_range: bool,
    below_lower_band: bool,
    rsi_oversold: bool,
) -> str:
    """Describe which entry conditions were not met.

    Args:
        regime_is_range: Whether the regime is RANGE.
        below_lower_band: Whether price is below the lower band.
        rsi_oversold: Whether RSI is below the entry threshold.

    Returns:
        A human-readable reason string listing the unmet conditions.
    """
    unmet_conditions: List[str] = []
    if not regime_is_range:
        unmet_conditions.append("regime!=RANGE")
    if not below_lower_band:
        unmet_conditions.append("close>=lower_band")
    if not rsi_oversold:
        unmet_conditions.append("rsi>=threshold")
    return "MR entry blocked — " + ", ".join(unmet_conditions)


def _mean_reversion_exit(
    position: Dict,
    latest_close: float,
    middle_band: float,
    atr_value: float,
    cfg: MeanReversionConfig,
) -> MeanReversionSignal:
    """Build the exit signal when a position is open.

    Args:
        position: Open-position dict with 'entry_price' and 'bars_held'.
        latest_close: Most recent close price.
        middle_band: Middle Bollinger band (mean-reversion target).
        atr_value: Latest Average True Range value.
        cfg: Mean-reversion configuration.

    Returns:
        A "sell" signal when an exit trigger fires, otherwise "hold".
    """
    entry_price = float(position.get("entry_price", 0.0))
    bars_held = int(position.get("bars_held", 0))
    atr_stop = entry_price - cfg.atr_stop_multiplier * atr_value

    reached_middle = latest_close >= middle_band
    hit_atr_stop = latest_close <= atr_stop
    time_stop_hit = bars_held >= cfg.time_stop_bars

    if reached_middle:
        reason = f"MR exit — reverted to middle band {middle_band:.4f}"
        return MeanReversionSignal(action="sell", reason=reason, limit_price=middle_band)
    if hit_atr_stop:
        reason = f"MR exit — ATR stop hit at {atr_stop:.4f}"
        return MeanReversionSignal(action="sell", reason=reason, limit_price=atr_stop)
    if time_stop_hit:
        reason = f"MR exit — time stop after {bars_held} bars"
        return MeanReversionSignal(action="sell", reason=reason, limit_price=latest_close)

    return MeanReversionSignal(action="hold", reason="MR position held", limit_price=0.0)
