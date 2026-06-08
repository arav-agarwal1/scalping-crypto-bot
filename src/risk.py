"""Position sizing and circuit breaker logic.

Scalping circuit breakers (daily loss, max trades, cooldown, max concurrent) are
preserved for the legacy scalping mode.  DCA+Grid uses the new drawdown-based
halt and per-ticker exposure cap; those are checked via separate helper methods.
"""

import logging
import math
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from src.config import Config
from src.config import PortfolioRiskConfig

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


class PortfolioRiskManager:
    """Portfolio-level risk overlay for the regime-gated mean-reversion engine.

    Two responsibilities:

    - **Quarter-Kelly position sizing.**  Full Kelly is f = (b*p - q) / b where
      b is the reward/risk ratio, p the win rate and q = 1 - p.  Only a quarter
      of that is used and the result is capped, to keep position sizes
      conservative even when the edge estimate is optimistic.  The win rate and
      reward/risk inputs are seeded from config and blended toward rolling
      realised statistics as closed trades accumulate.

    - **Drawdown circuit breaker.**  When equity falls to circuit_breaker_pct of
      the rolling peak, new entries are halted and a cooldown window is started.
    """

    kelly_multiplier: float
    kelly_cap: float
    circuit_breaker_pct: float
    cooldown_hours: int
    seed_win_rate: float
    seed_reward_risk: float
    kelly_full_weight_trades: int
    cooldown_until: Optional[datetime]

    def __init__(
        self,
        kelly_multiplier: float = 0.25,
        kelly_cap: float = 0.05,
        circuit_breaker_pct: float = 0.95,
        cooldown_hours: int = 12,
        seed_win_rate: float = 0.5,
        seed_reward_risk: float = 1.5,
        kelly_full_weight_trades: int = 30,
    ) -> None:
        """Initialise the portfolio risk overlay.

        Args:
            kelly_multiplier: Fraction of full Kelly to use (0.25 = quarter-Kelly).
            kelly_cap: Absolute cap on the returned fraction (e.g. 0.05 = 5%).
            circuit_breaker_pct: Equity-to-peak ratio that halts new entries.
            cooldown_hours: Cooldown length after the breaker trips.
            seed_win_rate: Prior win rate used before enough trades accumulate.
            seed_reward_risk: Prior reward/risk ratio used before enough trades.
            kelly_full_weight_trades: Trade count at which rolling stats fully
                replace the seeds in the blend.
        """
        self.kelly_multiplier = kelly_multiplier
        self.kelly_cap = kelly_cap
        self.circuit_breaker_pct = circuit_breaker_pct
        self.cooldown_hours = cooldown_hours
        self.seed_win_rate = seed_win_rate
        self.seed_reward_risk = seed_reward_risk
        self.kelly_full_weight_trades = kelly_full_weight_trades
        self.cooldown_until = None

    @classmethod
    def from_config(cls, portfolio_config: PortfolioRiskConfig) -> "PortfolioRiskManager":
        """Build a PortfolioRiskManager from a PortfolioRiskConfig dataclass.

        Args:
            portfolio_config: Parsed strategy.portfolio configuration.

        Returns:
            A PortfolioRiskManager initialised from the config values.
        """
        return cls(
            kelly_multiplier=portfolio_config.kelly_multiplier,
            kelly_cap=portfolio_config.kelly_cap,
            circuit_breaker_pct=portfolio_config.circuit_breaker_pct,
            cooldown_hours=portfolio_config.cooldown_hours,
            seed_win_rate=portfolio_config.seed_win_rate,
            seed_reward_risk=portfolio_config.seed_reward_risk,
            kelly_full_weight_trades=portfolio_config.kelly_full_weight_trades,
        )

    def quarter_kelly_fraction(self, win_rate: float, reward_risk_ratio: float) -> float:
        """Compute the quarter-Kelly equity fraction for a trade.

        Full Kelly is f = (b*p - q) / b with b = reward_risk_ratio, p = win_rate,
        q = 1 - win_rate.  The returned value is kelly_multiplier * f, floored at
        0.0 and capped at kelly_cap.

        Args:
            win_rate: Estimated probability of a winning trade, in [0, 1].
            reward_risk_ratio: Average win size divided by average loss size.

        Returns:
            The fraction of equity to risk, in [0.0, kelly_cap].
        """
        invalid_ratio = reward_risk_ratio <= 0.0
        if invalid_ratio:
            return 0.0

        win_probability = win_rate
        loss_probability = 1.0 - win_rate
        reward_risk = reward_risk_ratio
        full_kelly = (reward_risk * win_probability - loss_probability) / reward_risk

        fraction = self.kelly_multiplier * full_kelly

        below_floor = fraction < 0.0
        if below_floor:
            fraction = 0.0

        above_cap = fraction > self.kelly_cap
        if above_cap:
            fraction = self.kelly_cap

        return float(fraction)

    def position_size(self, equity: float, kelly_fraction: float, price: float) -> float:
        """Convert a Kelly fraction into a base-asset quantity.

        Args:
            equity: Current total equity in quote currency.
            kelly_fraction: Fraction of equity to deploy (from quarter_kelly_fraction).
            price: Current asset price.

        Returns:
            Quantity in base currency, floored to 8 decimals.  Returns 0.0 when
            the price is non-positive.
        """
        invalid_price = price <= 0.0
        if invalid_price:
            return 0.0

        dollar_allocation = equity * kelly_fraction
        raw_quantity = dollar_allocation / price
        floored_quantity = math.floor(raw_quantity * 1e8) / 1e8
        return float(floored_quantity)

    def check_circuit_breaker(self, current_equity: float, peak_equity: float) -> bool:
        """Return True when new entries should be halted on drawdown.

        Args:
            current_equity: Current total equity.
            peak_equity: Rolling peak equity since the session began.

        Returns:
            True when current_equity has fallen to circuit_breaker_pct of the
            peak (or below); False otherwise, including when no peak exists yet.
        """
        no_peak = peak_equity <= 0.0
        if no_peak:
            return False

        breached = current_equity <= peak_equity * self.circuit_breaker_pct
        return breached

    def start_cooldown(self, now: datetime) -> None:
        """Begin a cooldown window of cooldown_hours starting at `now`.

        Args:
            now: The current UTC time.
        """
        self.cooldown_until = now + timedelta(hours=self.cooldown_hours)

    def is_in_cooldown(self, now: datetime) -> bool:
        """Return True while `now` is before the cooldown deadline.

        Args:
            now: The current UTC time.

        Returns:
            True if a cooldown is active, False otherwise.
        """
        no_cooldown = self.cooldown_until is None
        if no_cooldown:
            return False

        in_cooldown = now < self.cooldown_until
        return in_cooldown

    def atr_stop_price(
        self, entry_price: float, atr_value: float, multiplier: float = 1.5
    ) -> float:
        """Compute the ATR-based hard-stop price for a long position.

        Args:
            entry_price: The fill price of the long entry.
            atr_value: The current Average True Range.
            multiplier: ATR multiple for the stop distance, default 1.5.

        Returns:
            The stop price = entry_price - multiplier * atr_value.
        """
        stop_price = entry_price - multiplier * atr_value
        return float(stop_price)

    def blended_kelly_inputs(self, closed_trades: List[Dict]) -> Tuple[float, float]:
        """Blend config-seeded Kelly inputs toward rolling realised statistics.

        The realised win rate and reward/risk ratio are computed from closed
        trades, then each is blended toward the seed with weight
        w = min(1.0, n / kelly_full_weight_trades), where n is the number of
        completed trades.  With no completed trades the seeds are returned
        unchanged.

        Args:
            closed_trades: Trade dicts; only those with a non-None 'pnl' count.

        Returns:
            Tuple of (win_rate, reward_risk_ratio) for quarter_kelly_fraction.
        """
        completed_trades = [t for t in closed_trades if t.get("pnl") is not None]
        trade_count = len(completed_trades)
        if trade_count == 0:
            return self.seed_win_rate, self.seed_reward_risk

        rolling_win_rate = self._rolling_win_rate(completed_trades)
        rolling_reward_risk = self._rolling_reward_risk(completed_trades)

        weight = min(1.0, trade_count / float(self.kelly_full_weight_trades))

        blended_win_rate = (1.0 - weight) * self.seed_win_rate + weight * rolling_win_rate
        blended_reward_risk = (
            (1.0 - weight) * self.seed_reward_risk + weight * rolling_reward_risk
        )
        return float(blended_win_rate), float(blended_reward_risk)

    def _rolling_win_rate(self, completed_trades: List[Dict]) -> float:
        """Compute the realised win rate from completed trades.

        Args:
            completed_trades: Trades with a non-None 'pnl'.

        Returns:
            Win rate in [0, 1]; the seed when the list is empty.
        """
        if len(completed_trades) == 0:
            return self.seed_win_rate

        winning_trades = [t for t in completed_trades if t["pnl"] > 0.0]
        win_count = len(winning_trades)
        total_count = len(completed_trades)
        return win_count / float(total_count)

    def _rolling_reward_risk(self, completed_trades: List[Dict]) -> float:
        """Compute the realised reward/risk ratio (avg win / avg loss).

        Args:
            completed_trades: Trades with a non-None 'pnl'.

        Returns:
            Reward/risk ratio; the seed when there are no wins or no losses.
        """
        gains: List[float] = []
        losses: List[float] = []
        for trade in completed_trades:
            pnl_value = trade["pnl"]
            if pnl_value > 0.0:
                gains.append(pnl_value)
            elif pnl_value < 0.0:
                losses.append(abs(pnl_value))

        no_gains = len(gains) == 0
        no_losses = len(losses) == 0
        if no_gains or no_losses:
            return self.seed_reward_risk

        average_gain = sum(gains) / len(gains)
        average_loss = sum(losses) / len(losses)

        loss_is_zero = average_loss == 0.0
        if loss_is_zero:
            return self.seed_reward_risk

        return average_gain / average_loss
