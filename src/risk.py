"""Position sizing and circuit breaker logic for the scalping bot."""

import logging
import math
from datetime import datetime
from datetime import timezone
from typing import Optional
from typing import Tuple

from src.config import Config

logger = logging.getLogger(__name__)


class RiskManager:
    """Tracks daily trading state and enforces circuit breakers.

    All circuit breakers are checked before every position open. If any
    breaker is tripped, no new positions are allowed.
    """

    def __init__(self, config: Config, starting_equity: float) -> None:
        """Initialize the risk manager for a new trading session.

        Args:
            config: Bot configuration.
            starting_equity: Account equity at the start of the day.
        """
        self.config = config
        self.starting_equity_today = starting_equity
        self.realized_pnl_today = 0.0
        self.trades_today = 0
        self.last_loss_time: Optional[datetime] = None
        self.current_open_positions = 0

    def can_open_position(self, current_equity: float) -> Tuple[bool, str]:
        """Check all circuit breakers and return whether a position can be opened.

        Checks are evaluated in order. The first one that fails is reported.

        Args:
            current_equity: Current account equity.

        Returns:
            Tuple of (can_open, reason_string).
            can_open is True only if all circuit breakers pass.
        """
        daily_ok, daily_reason = self._check_daily_loss_breaker(current_equity)
        if not daily_ok:
            logger.warning("Daily loss circuit breaker: %s", daily_reason)
            return False, daily_reason

        max_trades_ok, max_trades_reason = self._check_max_trades()
        if not max_trades_ok:
            logger.warning("Max trades breaker: %s", max_trades_reason)
            return False, max_trades_reason

        cooldown_ok, cooldown_reason = self._check_cooldown()
        if not cooldown_ok:
            logger.warning("Cooldown breaker: %s", cooldown_reason)
            return False, cooldown_reason

        concurrent_ok, concurrent_reason = self._check_max_concurrent()
        if not concurrent_ok:
            logger.warning("Max concurrent positions: %s", concurrent_reason)
            return False, concurrent_reason

        return True, "all checks passed"

    def calculate_position_size(
        self, equity: float, entry_price: float, stop_price: float
    ) -> float:
        """Compute position size in base currency using risk-based sizing.

        Formula: risk_dollars = equity * risk_per_trade (capped at 0.5%).
        stop_distance = entry_price - stop_price.
        size = risk_dollars / stop_distance.
        Rounded down to 8 decimal places (exchange minimum increment).

        Args:
            equity: Current account equity in quote currency.
            entry_price: Intended entry price.
            stop_price: Stop-loss price.

        Returns:
            Position size in base currency, floored to 8 decimal places.

        Raises:
            ValueError: If stop_price >= entry_price (no stop distance).
        """
        if stop_price >= entry_price:
            raise ValueError(
                f"stop_price ({stop_price}) must be below entry_price ({entry_price})"
            )

        risk_fraction = min(self.config.risk_per_trade, 0.005)
        risk_dollars = equity * risk_fraction
        stop_distance = entry_price - stop_price
        raw_size = risk_dollars / stop_distance
        floored_size = math.floor(raw_size * 1e8) / 1e8
        return float(floored_size)

    def record_trade_open(self) -> None:
        """Increment daily trade count and open position counter."""
        self.trades_today = self.trades_today + 1
        self.current_open_positions = self.current_open_positions + 1

    def record_trade_close(self, pnl: float) -> None:
        """Update daily PnL, decrement open positions, record loss time if applicable.

        Args:
            pnl: Realized profit or loss for the trade just closed.
        """
        self.realized_pnl_today = self.realized_pnl_today + pnl
        self.current_open_positions = self.current_open_positions - 1
        if pnl < 0.0:
            self.last_loss_time = datetime.now(tz=timezone.utc)

    def reset_for_new_day(self, equity: float) -> None:
        """Reset all daily state at UTC midnight.

        Args:
            equity: Current equity to use as the new day's starting equity.
        """
        self.starting_equity_today = equity
        self.realized_pnl_today = 0.0
        self.trades_today = 0
        self.last_loss_time = None

    def _check_daily_loss_breaker(self, current_equity: float) -> Tuple[bool, str]:
        """Check whether daily realized PnL has breached the circuit breaker threshold.

        Args:
            current_equity: Current account equity.

        Returns:
            Tuple of (passes, reason_string).
        """
        loss_limit = self.starting_equity_today * self.config.daily_loss_circuit_breaker
        daily_loss = self.realized_pnl_today

        breaker_tripped = daily_loss < -loss_limit
        if breaker_tripped:
            reason = (
                f"Daily loss of {abs(daily_loss):.2f} exceeds limit of {loss_limit:.2f} "
                f"({self.config.daily_loss_circuit_breaker * 100:.1f}% of "
                f"{self.starting_equity_today:.2f})"
            )
            return False, reason
        return True, "daily loss within limit"

    def _check_max_trades(self) -> Tuple[bool, str]:
        """Check whether the maximum daily trade count has been reached.

        Returns:
            Tuple of (passes, reason_string).
        """
        limit_reached = self.trades_today >= self.config.max_trades_per_day
        if limit_reached:
            reason = (
                f"Max trades per day ({self.config.max_trades_per_day}) reached. "
                f"Today's count: {self.trades_today}"
            )
            return False, reason
        return True, "trade count within limit"

    def _check_cooldown(self) -> Tuple[bool, str]:
        """Check whether the cooldown period after a loss has elapsed.

        Returns:
            Tuple of (passes, reason_string).
        """
        if self.last_loss_time is None:
            return True, "no recent loss"

        now = datetime.now(tz=timezone.utc)
        minutes_since_loss = (now - self.last_loss_time).total_seconds() / 60.0
        cooldown_minutes = float(self.config.cooldown_after_loss_minutes)

        still_cooling_down = minutes_since_loss < cooldown_minutes
        if still_cooling_down:
            remaining_minutes = cooldown_minutes - minutes_since_loss
            reason = (
                f"Cooldown active: {remaining_minutes:.1f} minutes remaining "
                f"(cooldown is {cooldown_minutes:.0f} minutes after a loss)"
            )
            return False, reason
        return True, "cooldown elapsed"

    def _check_max_concurrent(self) -> Tuple[bool, str]:
        """Check whether the maximum number of concurrent positions is already open.

        Returns:
            Tuple of (passes, reason_string).
        """
        max_concurrent = 1
        at_limit = self.current_open_positions >= max_concurrent
        if at_limit:
            reason = (
                f"Already have {self.current_open_positions} open position(s). "
                "Maximum concurrent positions is 1."
            )
            return False, reason
        return True, "no concurrent positions"
