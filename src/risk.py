"""Position sizing and circuit breaker logic.

Scalping circuit breakers (daily loss, max trades, cooldown, max concurrent) are
preserved for the legacy scalping mode.  DCA+Grid uses the new drawdown-based
halt and per-ticker exposure cap; those are checked via separate helper methods.
"""

import logging
import math
from datetime import datetime
from datetime import timezone
from typing import Optional
from typing import Tuple

from src.config import Config

logger = logging.getLogger(__name__)


class RiskManager:
    """Tracks trading state and enforces circuit breakers.

    Scalping mode: can_open_position() gates every new position.
    DCA+Grid mode: can_grid_buy(), check_total_drawdown_halt(), and
    check_per_ticker_exposure() are used instead of can_open_position().
    """

    def __init__(self, config: Config, starting_equity: float) -> None:
        """Initialize the risk manager for a new trading session.

        Args:
            config: Bot configuration.
            starting_equity: Account equity at the start of the session.
        """
        self.config = config
        self.starting_equity_today = starting_equity
        self.peak_equity = starting_equity
        self.realized_pnl_today = 0.0
        self.trades_today = 0
        self.grid_buys_today = 0
        self.last_loss_time: Optional[datetime] = None
        # Scalping-only field kept for backward compat.
        self.current_open_positions = 0

    # -----------------------------------------------------------------------
    # Scalping gate (unchanged for legacy mode)
    # -----------------------------------------------------------------------

    def can_open_position(self, current_equity: float) -> Tuple[bool, str]:
        """Check all scalping circuit breakers.

        Checks are evaluated in order; the first failure is reported.

        Args:
            current_equity: Current account equity.

        Returns:
            Tuple of (can_open, reason_string).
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

        Scalping-only helper.  Risk is capped at 0.5% of equity regardless
        of config to prevent over-sizing.

        Args:
            equity: Current account equity in quote currency.
            entry_price: Intended entry price.
            stop_price: Stop-loss price.

        Returns:
            Position size in base currency, floored to 8 decimal places.

        Raises:
            ValueError: If stop_price >= entry_price.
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
        """Increment daily trade count and open position counter (scalping)."""
        self.trades_today = self.trades_today + 1
        self.current_open_positions = self.current_open_positions + 1

    def record_trade_close(self, pnl: float) -> None:
        """Update daily PnL, decrement open positions, record loss time (scalping).

        Args:
            pnl: Realized profit or loss for the trade just closed.
        """
        self.realized_pnl_today = self.realized_pnl_today + pnl
        self.current_open_positions = self.current_open_positions - 1
        if pnl < 0.0:
            self.last_loss_time = datetime.now(tz=timezone.utc)

    def reset_for_new_day(self, equity: float) -> None:
        """Reset all daily counters at UTC midnight.

        Args:
            equity: Current equity to use as the new day's starting equity.
        """
        self.starting_equity_today = equity
        self.realized_pnl_today = 0.0
        self.trades_today = 0
        self.grid_buys_today = 0
        self.last_loss_time = None

    def update_peak_equity(self, current_equity: float) -> None:
        """Update the all-time peak equity if current_equity is a new high.

        Called periodically by the DCA/Grid strategies to keep the drawdown
        circuit breaker calibrated.

        Args:
            current_equity: Latest total equity estimate.
        """
        is_new_high = current_equity > self.peak_equity
        if is_new_high:
            self.peak_equity = current_equity

    # -----------------------------------------------------------------------
    # DCA + Grid circuit breakers
    # -----------------------------------------------------------------------

    def can_grid_buy(self) -> Tuple[bool, str]:
        """Check whether a new grid buy order is permitted today.

        Counts only grid buy orders, not DCA purchases or grid sells.
        The daily limit is config.strategy.risk.max_grid_buys_per_day.

        Returns:
            Tuple of (can_buy, reason_string).
        """
        max_buys = self.config.strategy.risk.max_grid_buys_per_day
        limit_reached = self.grid_buys_today >= max_buys
        if limit_reached:
            reason = (
                f"Max grid buys per day ({max_buys}) reached. "
                f"Today's count: {self.grid_buys_today}"
            )
            return False, reason
        return True, "grid buy count within limit"

    def record_grid_buy(self) -> None:
        """Increment the daily grid buy counter."""
        self.grid_buys_today = self.grid_buys_today + 1

    def record_realized_pnl(self, pnl: float) -> None:
        """Add a closed DCA/grid cycle's net PnL to today's totals.

        Unlike record_trade_close this does not touch the scalping
        open-position counter or loss cooldown.

        Args:
            pnl: Net realized profit or loss of the completed cycle.
        """
        self.realized_pnl_today = self.realized_pnl_today + pnl
        self.trades_today = self.trades_today + 1

    def check_total_drawdown_halt(self, current_equity: float) -> Tuple[bool, str]:
        """Check whether the all-time drawdown circuit breaker should fire.

        If equity is more than total_drawdown_halt_pct below the peak,
        all new buys (DCA and grid) should be halted.  Sells may continue.

        Args:
            current_equity: Current total equity (cash + open position values).

        Returns:
            Tuple of (should_halt, reason_string).
            should_halt is True when buys must be suspended.
        """
        halt_pct = self.config.strategy.risk.total_drawdown_halt_pct
        if self.peak_equity <= 0.0:
            return False, "no peak equity established yet"

        drawdown = (self.peak_equity - current_equity) / self.peak_equity
        breaker_tripped = drawdown >= halt_pct
        if breaker_tripped:
            reason = (
                f"Drawdown halt: equity={current_equity:.2f} peak={self.peak_equity:.2f} "
                f"drawdown={drawdown * 100:.1f}% >= {halt_pct * 100:.1f}%"
            )
            logger.warning("Drawdown circuit breaker: %s", reason)
            return True, reason

        return False, f"drawdown {drawdown * 100:.1f}% within limit"

    def check_per_ticker_exposure(
        self,
        ticker_position_value: float,
        sub_strategy_allocation: float,
        cap_pct: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Check whether adding to a position would breach the per-ticker exposure cap.

        Args:
            ticker_position_value: Current market value of open positions in this ticker.
            sub_strategy_allocation: Total equity allocated to this sub-strategy.
            cap_pct: Maximum fraction of sub-strategy allocation allowed in one ticker.
                     Defaults to config.strategy.risk.per_ticker_exposure_cap_pct.

        Returns:
            Tuple of (under_cap, reason_string).
            under_cap is True when it is safe to add more.
        """
        if cap_pct is None:
            cap_pct = self.config.strategy.risk.per_ticker_exposure_cap_pct

        if sub_strategy_allocation <= 0.0:
            return False, "sub-strategy allocation is zero"

        exposure_fraction = ticker_position_value / sub_strategy_allocation
        at_or_above_cap = exposure_fraction >= cap_pct
        if at_or_above_cap:
            reason = (
                f"Per-ticker cap reached: position_value={ticker_position_value:.2f} "
                f"allocation={sub_strategy_allocation:.2f} "
                f"exposure={exposure_fraction * 100:.1f}% >= cap={cap_pct * 100:.1f}%"
            )
            return False, reason

        return True, f"exposure {exposure_fraction * 100:.1f}% under cap"

    # -----------------------------------------------------------------------
    # Scalping private helpers (unchanged)
    # -----------------------------------------------------------------------

    def _check_daily_loss_breaker(self, current_equity: float) -> Tuple[bool, str]:
        """Check whether daily realized PnL has breached the circuit breaker threshold.

        Scalping-mode only.  DCA+Grid uses check_total_drawdown_halt instead.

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
        """Check whether the maximum daily trade count has been reached (scalping).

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
        """Check whether the cooldown period after a loss has elapsed (scalping).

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
        """Check whether the maximum number of concurrent positions is already open (scalping).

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
