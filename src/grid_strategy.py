"""Grid trading sub-strategy — multi-symbol.

Manages independent buy/sell limit order grids on multiple symbols simultaneously.
Each symbol runs an isolated SingleGridState.  Extension halts and sentiment pauses
are per-symbol — one symbol crashing does not pause another.

Extension halt: when price falls more than extension_halt_threshold band-widths
below the lower Bollinger Band for a given symbol, new buy orders for that symbol
are suspended until price recovers above the lower band for extension_resume_hours.
Sells are never affected.
"""

import asyncio
import logging
import math
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from src.config import Config
from src.config import GridConfig
from src.ledger import Ledger
from src.notifier import Notifier
from src.range_calibrator import RangeCalibrator
from src.signals import should_grid_buy

logger = logging.getLogger(__name__)

_ORDER_POLL_INTERVAL_SECONDS = 2.0
_CALIBRATION_PRICE_BACKOFFS = [2.0, 5.0, 10.0]


class SingleGridState:
    """Mutable per-symbol state for one independent price grid."""

    def __init__(self, symbol: str, allocation_pct: float) -> None:
        """Initialise empty state for a symbol.

        Args:
            symbol: Trading pair, e.g. 'SOL-USD'.
            allocation_pct: Fraction of total equity allocated to this grid.
        """
        self.symbol = symbol
        self.allocation_pct = allocation_pct
        # order_id -> metadata dict
        self.active_orders: Dict[str, Dict] = {}
        # level index -> order_id
        self.buy_orders: Dict[int, str] = {}
        self.sell_orders: Dict[int, str] = {}
        self.grid_levels: List[float] = []
        self.current_range: Optional[Dict] = None
        self.last_pause_time: Optional[datetime] = None
        self.realized_pnl: float = 0.0
        self.total_fees: float = 0.0
        self.completed_cycles: int = 0
        self.last_calibration_date: Optional[str] = None
        self.extension_active: bool = False
        self.last_extension_halt_time: Optional[datetime] = None
        self.extension_above_lower_since: Optional[datetime] = None


class GridStrategy:
    """Manages independent buy/sell limit order grids across multiple symbols.

    Each symbol's grid is recalibrated at UTC midnight. Order polling detects fills
    and places paired orders.  Extension halts and sentiment pauses are isolated
    per symbol — SOL crashing does not pause AVAX.
    """

    def __init__(
        self,
        config: Config,
        exchange,
        news_feed,
        ledger: Ledger,
        notifier: Notifier,
        range_calibrator: RangeCalibrator,
        risk_guard=None,
    ) -> None:
        """Initialise an independent SingleGridState for each configured symbol.

        Args:
            config: Bot configuration.
            exchange: Exchange with limit order and price query methods.
            news_feed: NewsFeed for sentiment gating.
            ledger: Ledger for recording fills and calibrations.
            notifier: Notifier for Discord alerts.
            range_calibrator: RangeCalibrator for daily BB range computation.
            risk_guard: DcaGridRiskGuard checked before every buy.  Required in
                live mode; optional for paper so unit tests can omit it.

        Raises:
            ValueError: If mode is live and no risk_guard is supplied.
        """
        if config.mode == "live" and risk_guard is None:
            raise ValueError("GridStrategy refuses to run in live mode without a risk guard")
        self.config = config
        self.grid_config: GridConfig = config.strategy.grid
        self.exchange = exchange
        self.news_feed = news_feed
        self.ledger = ledger
        self.notifier = notifier
        self.range_calibrator = range_calibrator
        self.risk_guard = risk_guard
        # True while resting buys are cancelled because of a risk block.
        self._buys_cancelled_for_risk = False

        self.grids: Dict[str, SingleGridState] = {}
        for sym_alloc in self.grid_config.symbols:
            self.grids[sym_alloc.symbol] = SingleGridState(
                symbol=sym_alloc.symbol,
                allocation_pct=sym_alloc.allocation_pct,
            )

        if self.risk_guard is not None:
            self.risk_guard.register_resting_buy_provider(self.get_resting_buy_notional)

    def _grid_capital(self) -> float:
        """Capital the grid sizes orders from (real balance in live mode).

        Returns:
            USD capital; paper_starting_equity when no risk guard is attached.
        """
        if self.risk_guard is None:
            return float(self.config.paper_starting_equity)
        return self.risk_guard.grid_capital()

    def get_resting_buy_notional(self) -> Dict[str, float]:
        """Return {symbol: USD notional of this strategy's resting buy orders}."""
        result: Dict[str, float] = {}
        for symbol, state in self.grids.items():
            total = 0.0
            for meta in state.active_orders.values():
                if meta["side"] == "buy":
                    total = total + meta["price"] * meta["size"]
            result[symbol] = total
        return result

    def _check_buy_risk(self, symbol: str, order_notional: float) -> Tuple[bool, str]:
        """Ask the risk guard whether a grid buy may be placed.

        Args:
            symbol: Trading pair.
            order_notional: USD value of the proposed order.

        Returns:
            Tuple of (allowed, reason).  Always allowed without a guard.
        """
        if self.risk_guard is None:
            return True, "no risk guard attached"
        return self.risk_guard.check_buy(symbol, order_notional, is_grid=True)

    async def enforce_risk_blocks(self) -> None:
        """Cancel resting buys while a risk block is active; restore them after.

        A drawdown halt is latched, so its buys never come back.  A daily-cap block
        clears at the UTC day rollover, after which every symbol is recalibrated
        so its buy ladder is re-placed.
        """
        if self.risk_guard is None:
            return
        blocked, reason = self.risk_guard.buys_blocked()
        if blocked:
            has_resting_buys = False
            for state in self.grids.values():
                if len(state.buy_orders) > 0:
                    has_resting_buys = True
            if has_resting_buys:
                logger.warning("Cancelling all resting grid buys — %s", reason)
                for symbol in list(self.grids.keys()):
                    await self._cancel_all_buy_orders(symbol)
                if not self._buys_cancelled_for_risk:
                    await self.notifier.notify_circuit_breaker(
                        f"Grid buys suspended and resting buys cancelled: {reason}"
                    )
            self._buys_cancelled_for_risk = True
            return

        if self._buys_cancelled_for_risk:
            self._buys_cancelled_for_risk = False
            logger.info("Risk block cleared — re-placing grid buy ladders")
            await self.notifier.notify_info("Grid buys resumed — daily risk limits reset")
            for symbol in list(self.grids.keys()):
                await self.recalibrate(symbol)

    def cancel_all_resting_orders(self) -> List[str]:
        """Cancel every resting buy and sell this strategy placed (shutdown path).

        Returns:
            Descriptions of orders that could NOT be cancelled (empty on success).
        """
        cancel_fn = getattr(self.exchange, "cancel_order", None)
        not_cancelled: List[str] = []
        for symbol, state in self.grids.items():
            for order_id, meta in list(state.active_orders.items()):
                description = (
                    f"{symbol} {meta['side']} {meta['size']:.8f} @ {meta['price']:.4f} "
                    f"(order_id={order_id})"
                )
                if cancel_fn is None:
                    not_cancelled.append(description)
                    continue
                try:
                    cancelled = cancel_fn(order_id)
                except Exception as exc:
                    logger.error("Shutdown: failed to cancel %s: %s", description, exc)
                    not_cancelled.append(description)
                    continue
                if cancelled is False:
                    not_cancelled.append(description)
                    continue
                logger.info("Shutdown: cancelled %s", description)
                state.active_orders.pop(order_id, None)
            state.buy_orders = {}
            state.sell_orders = {}
        return not_cancelled
    async def run(self) -> None:
        """Main loop — calibrates all symbols then polls for fills and recalibration.

        Runs until cancelled.
        """
        symbol_list = list(self.grids.keys())
        logger.info(
            "Grid strategy started: %d symbols: %s levels=%d",
            len(symbol_list),
            symbol_list,
            self.grid_config.levels,
        )

        await self.notifier.notify_info(
            f"Grid strategy online — {len(symbol_list)} symbols: "
            f"{', '.join(symbol_list)}. Calibrating…"
        )

        for symbol in symbol_list:
            await self.recalibrate(symbol)

        symbol_summaries = []
        for symbol, state in self.grids.items():
            entry: Dict = {
                "symbol": symbol,
                "allocation_pct": state.allocation_pct,
                "equity": state.allocation_pct * self._grid_capital(),
                "active_buys": len(state.buy_orders),
            }
            if state.current_range is not None:
                entry["lower"] = state.current_range["lower"]
                entry["upper"] = state.current_range["upper"]
            symbol_summaries.append(entry)
        await self.notifier.notify_grid_multi_start(symbol_summaries)

        halt_state_prev: Dict[str, bool] = {
            s: self.grids[s].extension_active for s in self.grids
        }

        try:
            while True:
                await asyncio.sleep(_ORDER_POLL_INTERVAL_SECONDS)

                for symbol, state in self.grids.items():
                    current_price = self.exchange.get_latest_price(symbol)
                    self._update_extension_state(symbol, current_price)
                    is_halted_now = state.extension_active
                    was_halted = halt_state_prev[symbol]

                    if is_halted_now and not was_halted:
                        logger.warning(
                            "Grid buy halted — %s price extended below band", symbol
                        )
                        await self.notifier.notify_info(
                            f"Grid buy halted — {symbol}: price extended below band"
                        )
                    elif not is_halted_now and was_halted:
                        logger.info(
                            "Grid buy resumed — %s above lower band for %dh",
                            symbol,
                            self.grid_config.extension_resume_hours,
                        )
                        await self.notifier.notify_info(
                            f"Grid buy resumed — {symbol}: price above lower band for "
                            f"{self.grid_config.extension_resume_hours}h"
                        )
                    halt_state_prev[symbol] = is_halted_now

                await self._check_for_fills()
                await self.enforce_risk_blocks()
                await self._check_daily_recalibration()
        except asyncio.CancelledError:
            logger.info("Grid strategy cancelled cleanly")
            raise

    async def setup_grid(
        self,
        symbol: str,
        lower: float,
        upper: float,
        current_price: float,
        is_initial_setup: bool = False,
    ) -> None:
        """Place initial grid buy orders for one symbol.

        Buys are skipped if the extension halt is active.  The sentiment gate is
        also applied unless is_initial_setup is True — on the very first setup of
        a session the bot places resting limit buys that only fill if price moves
        down, so blocking them on news is unnecessary and prevents the grid from
        ever starting.

        Args:
            symbol: Trading pair to set up.
            lower: Grid floor (BB lower bound).
            upper: Grid ceiling (BB upper bound).
            current_price: Current market price.
            is_initial_setup: When True, bypass the sentiment gate.
        """
        state = self.grids[symbol]

        band_width = upper - lower
        if band_width > 0.0:
            outside_high = current_price > upper + 5.0 * band_width
            outside_low = current_price < lower - 5.0 * band_width
            if outside_high or outside_low:
                logger.error(
                    "Grid setup aborted — %s: current_price=%.4f is >5x band-width "
                    "outside calibrated range [%.4f, %.4f] (band_width=%.4f). "
                    "Possible stale or wrong price.",
                    symbol,
                    current_price,
                    lower,
                    upper,
                    band_width,
                )
                await self.notifier.notify_error(
                    f"Grid setup aborted — {symbol}: price {current_price:.4f} is "
                    f"outside range [{lower:.4f}, {upper:.4f}] by >5x band width. "
                    "Check price feed. No orders placed."
                )
                return

        if self.risk_guard is not None:
            await self.risk_guard.refresh()

        levels = self.grid_config.levels
        spacing = self.grid_config.spacing_pct
        symbol_equity = state.allocation_pct * self._grid_capital()
        per_level_dollars = _compute_per_level_dollars(
            equity=symbol_equity,
            levels=levels,
        )

        state.grid_levels = _build_grid_levels(
            current_price=current_price,
            levels=levels,
            spacing_pct=spacing,
        )

        self._update_extension_state(symbol, current_price)

        half = levels // 2

        if state.current_range is not None:
            bb_lower_log = state.current_range["lower"]
            bb_upper_log = state.current_range["upper"]
            band_width_log = bb_upper_log - bb_lower_log
            if band_width_log > 0.0:
                ext_ratio_log = (current_price - bb_lower_log) / band_width_log
                logger.info(
                    "Extension state: %s price=%.4f lower=%.4f ratio=%.4f "
                    "threshold=%.4f halted=%s",
                    symbol,
                    current_price,
                    bb_lower_log,
                    ext_ratio_log,
                    self.grid_config.extension_halt_threshold,
                    state.extension_active,
                )

        if is_initial_setup:
            buy_ok = True
            buy_reason = "initial setup — sentiment gate bypassed"
        else:
            buy_ok, buy_reason = self._is_sentiment_clear(symbol)

        logger.info(
            "Sentiment gate: %s buy_ok=%s reason=%s",
            symbol,
            buy_ok,
            buy_reason,
        )

        for i in range(half):
            level_price = state.grid_levels[i]
            logger.debug(
                "Level %d: %s price=%.4f floor=%.4f extension_halted=%s buy_ok=%s",
                i,
                symbol,
                level_price,
                lower,
                state.extension_active,
                buy_ok,
            )

            below_range_floor = level_price < lower
            if below_range_floor:
                logger.debug("Level %d: %s SKIP — below grid floor %.4f", i, symbol, lower)
                continue

            if state.extension_active:
                logger.debug("Level %d: %s SKIP — extension halt active", i, symbol)
                continue

            if buy_ok:
                base_size = per_level_dollars / level_price
                base_size = math.floor(base_size * 1e8) / 1e8
                risk_ok, risk_reason = self._check_buy_risk(symbol, base_size * level_price)
                if not risk_ok:
                    logger.warning(
                        "Level %d: %s SKIP — risk: %s", i, symbol, risk_reason
                    )
                    continue
                order_id = self.exchange.place_limit_buy(symbol, base_size, level_price)
                state.buy_orders[i] = order_id
                state.active_orders[order_id] = {
                    "side": "buy",
                    "level": i,
                    "price": level_price,
                    "size": base_size,
                    "symbol": symbol,
                }
                logger.info(
                    "GRID_LEVEL symbol=%s side=buy level=%d price=%.4f size=%.8f",
                    symbol,
                    i,
                    level_price,
                    base_size,
                )
            else:
                logger.debug(
                    "Level %d: %s SKIP — sentiment gate: %s", i, symbol, buy_reason
                )

        buys_placed = len(state.buy_orders)
        logger.info(
            "Grid setup complete: symbol=%s range=[%.4f,%.4f] current=%.4f active_buys=%d",
            symbol,
            lower,
            upper,
            current_price,
            buys_placed,
        )
        await self.notifier.notify_grid_setup(
            symbol=symbol,
            lower=lower,
            upper=upper,
            current_price=current_price,
            buys_placed=buys_placed,
        )

    async def handle_buy_fill(self, order_id: str, order_meta: Dict) -> None:
        """React to a buy fill by placing a paired limit sell one spacing above.

        Args:
            order_id: The order ID that filled.
            order_meta: Metadata dict for the filled buy order.
        """
        symbol = order_meta["symbol"]
        state = self.grids[symbol]
        level = order_meta["level"]
        buy_price = order_meta["price"]
        base_size = order_meta["size"]

        if self.risk_guard is not None:
            self.risk_guard.record_grid_buy_fill()

        fill_time = datetime.now(tz=timezone.utc)
        buy_fee = buy_price * base_size * self.config.paper_taker_fee_pct
        trade_id = self.ledger.insert_trade_open(
            symbol=symbol,
            mode=self.config.mode,
            entry_time=fill_time,
            entry_price=buy_price,
            entry_order_id=order_id,
            size=base_size,
            tp_price=0.0,
            sl_price=0.0,
            signal_reasons={"grid_buy": True},
            strategy="grid",
            grid_level=level,
        )

        sell_price = buy_price * (1.0 + self.grid_config.spacing_pct)
        sell_order_id = self.exchange.place_limit_sell(symbol, base_size, sell_price)
        state.sell_orders[level] = sell_order_id
        state.active_orders[sell_order_id] = {
            "side": "sell",
            "level": level,
            "price": sell_price,
            "size": base_size,
            "symbol": symbol,
            "buy_trade_id": trade_id,
            "buy_fee": buy_fee,
        }
        logger.info(
            "Buy filled: %s level=%d buy=%.4f sell=%.4f",
            symbol,
            level,
            buy_price,
            sell_price,
        )
        await self.notifier.notify_grid_buy_fill(
            symbol=symbol,
            level=level,
            price=buy_price,
            size=base_size,
        )

    async def handle_sell_fill(self, order_id: str, order_meta: Dict) -> None:
        """React to a sell fill by completing the cycle and optionally rebuying.

        Sells are never blocked by the extension halt — only the rebuy is gated.

        Args:
            order_id: The sell order ID that filled.
            order_meta: Metadata dict for the filled sell order.
        """
        symbol = order_meta["symbol"]
        state = self.grids[symbol]
        level = order_meta["level"]
        sell_price = order_meta["price"]
        base_size = order_meta["size"]
        buy_trade_id = order_meta.get("buy_trade_id")
        buy_fee = order_meta.get("buy_fee", 0.0)

        sell_fee = sell_price * base_size * self.config.paper_taker_fee_pct
        total_fees = buy_fee + sell_fee

        buy_price = sell_price / (1.0 + self.grid_config.spacing_pct)
        gross_pnl = (sell_price - buy_price) * base_size
        net_pnl = gross_pnl - total_fees

        state.realized_pnl = state.realized_pnl + net_pnl
        state.total_fees = state.total_fees + total_fees
        state.completed_cycles = state.completed_cycles + 1
        if self.risk_guard is not None:
            self.risk_guard.record_cycle_pnl(net_pnl)

        fill_time = datetime.now(tz=timezone.utc)
        if buy_trade_id is not None:
            self.ledger.update_trade_close(
                trade_id=buy_trade_id,
                exit_time=fill_time,
                exit_price=sell_price,
                exit_reason="grid_sell",
                fees_paid=total_fees,
                pnl=net_pnl,
            )

        logger.info(
            "Grid cycle complete: %s level=%d net_pnl=%.4f total_cycles=%d",
            symbol,
            level,
            net_pnl,
            state.completed_cycles,
        )
        await self.notifier.notify_grid_cycle_complete(
            symbol=symbol,
            level=level,
            net_pnl=net_pnl,
        )

        current_price = self.exchange.get_latest_price(symbol)
        self._update_extension_state(symbol, current_price)

        if state.extension_active:
            logger.info(
                "Rebuy at level %d skipped — extension halt active (%s)", level, symbol
            )
            return

        buy_ok, buy_reason = self._is_sentiment_clear(symbol)
        if buy_ok:
            symbol_equity = state.allocation_pct * self._grid_capital()
            per_level_dollars = _compute_per_level_dollars(
                equity=symbol_equity,
                levels=self.grid_config.levels,
            )
            rebuy_price = buy_price
            rebuy_size = per_level_dollars / rebuy_price
            rebuy_size = math.floor(rebuy_size * 1e8) / 1e8
            risk_ok, risk_reason = self._check_buy_risk(symbol, rebuy_size * rebuy_price)
            if not risk_ok:
                logger.warning(
                    "Rebuy at level %d skipped — risk (%s): %s", level, symbol, risk_reason
                )
                return
            rebuy_order_id = self.exchange.place_limit_buy(symbol, rebuy_size, rebuy_price)
            state.buy_orders[level] = rebuy_order_id
            state.active_orders[rebuy_order_id] = {
                "side": "buy",
                "level": level,
                "price": rebuy_price,
                "size": rebuy_size,
                "symbol": symbol,
            }
        else:
            logger.info("Rebuy at level %d skipped — sentiment: %s", level, buy_reason)
            if state.last_pause_time is None:
                state.last_pause_time = datetime.now(tz=timezone.utc)
                await self.notifier.notify_info(
                    f"Grid buy paused — {symbol}: {buy_reason}"
                )

    async def recalibrate(self, symbol: str) -> None:
        """Recompute the BB grid range for one symbol and replace buy orders.

        Uses the ticker (bid/ask) endpoint for the current price — the same path
        as the FILL_CHECK loop, which is more reliable than the candle endpoint
        for low-volume windows.  Falls back to the last cached price from FILL_CHECK
        if all ticker retries fail.  Records each attempt in grid_health.

        Args:
            symbol: The trading pair to recalibrate.
        """
        state = self.grids[symbol]
        new_range = self.range_calibrator.compute_range(symbol)

        current_price: Optional[float] = None
        last_exc: Optional[Exception] = None
        used_fallback = False

        for attempt in range(len(_CALIBRATION_PRICE_BACKOFFS) + 1):
            if attempt > 0:
                wait = _CALIBRATION_PRICE_BACKOFFS[attempt - 1]
                logger.warning(
                    "Calibration price fetch attempt %d failed for %s, retrying in %.0fs: %s",
                    attempt,
                    symbol,
                    wait,
                    last_exc,
                )
                await asyncio.sleep(wait)
            try:
                current_price = self.exchange.get_ticker_price(symbol)
                break
            except Exception as exc:
                last_exc = exc

        if current_price is None:
            try:
                current_price = self.exchange.get_latest_price(symbol)
                used_fallback = True
                logger.warning(
                    "CALIBRATION_FALLBACK symbol=%s used_cached_price=%.4f age_source=FILL_CHECK",
                    symbol,
                    current_price,
                )
            except Exception as fallback_exc:
                logger.error(
                    "Grid setup skipped — %s: ticker failed after %d retries and no cached "
                    "price available: %s",
                    symbol,
                    len(_CALIBRATION_PRICE_BACKOFFS),
                    fallback_exc,
                )
                self.ledger.record_grid_health(symbol=symbol, success=False)
                await self.notifier.notify_calibration_failure(
                    symbol,
                    f"REST price fetch failed after {len(_CALIBRATION_PRICE_BACKOFFS)} retries "
                    f"and no cached price — {fallback_exc}",
                )
                return

        self.ledger.record_grid_health(
            symbol=symbol, success=True, used_fallback=used_fallback
        )

        old_range = state.current_range
        if old_range is not None:
            overlap = _ranges_overlap(
                old_range["lower"],
                old_range["upper"],
                new_range["lower"],
                new_range["upper"],
            )
            if not overlap:
                logger.info(
                    "Grid range fully disjoint for %s — cancelling all buy orders", symbol
                )
            else:
                logger.info(
                    "Grid range overlaps for %s — replacing buy orders at new levels",
                    symbol,
                )

        await self._cancel_all_buy_orders(symbol)

        state.current_range = new_range
        state.buy_orders = {}

        is_first_calibration = state.last_calibration_date is None
        await self.setup_grid(
            symbol=symbol,
            lower=new_range["lower"],
            upper=new_range["upper"],
            current_price=current_price,
            is_initial_setup=is_first_calibration,
        )

        calibration_date = datetime.now(tz=timezone.utc).date().isoformat()
        state.last_calibration_date = calibration_date

        self.ledger.insert_grid_calibration(
            symbol=symbol,
            computed_at=datetime.now(tz=timezone.utc),
            lower_bound=new_range["lower"],
            upper_bound=new_range["upper"],
            mid_price=new_range["mid"],
            levels=self.grid_config.levels,
            spacing_pct=self.grid_config.spacing_pct,
        )

    def _update_extension_state(
        self,
        symbol: str,
        current_price: float,
        now: Optional[datetime] = None,
    ) -> None:
        """Update the extension halt state for one symbol.

        Halt activates when (current_price - bb_lower) / band_width < threshold.
        Halt clears only after price has been >= bb_lower for extension_resume_hours.

        Args:
            symbol: The trading pair to update.
            current_price: Current market price.
            now: Override for the current time (used in tests).
        """
        state = self.grids[symbol]
        if state.current_range is None:
            return
        if now is None:
            now = datetime.now(tz=timezone.utc)

        bb_lower = state.current_range["lower"]
        bb_upper = state.current_range["upper"]
        band_width = bb_upper - bb_lower
        if band_width <= 0.0:
            return

        extension_ratio = (current_price - bb_lower) / band_width
        threshold = self.grid_config.extension_halt_threshold

        is_below_threshold = extension_ratio < threshold
        if is_below_threshold:
            if not state.extension_active:
                state.extension_active = True
                state.last_extension_halt_time = now
                state.extension_above_lower_since = None
                logger.warning(
                    "Grid buy halted — %s price extended below band: "
                    "price=%.4f lower=%.4f ratio=%.4f threshold=%.4f",
                    symbol,
                    current_price,
                    bb_lower,
                    extension_ratio,
                    threshold,
                )
            return

        if not state.extension_active:
            return

        is_above_lower = current_price >= bb_lower
        if is_above_lower:
            if state.extension_above_lower_since is None:
                state.extension_above_lower_since = now
            seconds_above = (now - state.extension_above_lower_since).total_seconds()
            hours_above = seconds_above / 3600.0
            resume_hours = float(self.grid_config.extension_resume_hours)
            has_waited = hours_above >= resume_hours
            if has_waited:
                state.extension_active = False
                state.extension_above_lower_since = None
                logger.info(
                    "Extension halt cleared for %s — above lower band %.1fh",
                    symbol,
                    hours_above,
                )
        else:
            state.extension_above_lower_since = None

    def _is_sentiment_clear(self, symbol: str) -> Tuple[bool, str]:
        """Return (clear, reason) for the buy-side sentiment gate for one symbol.

        Args:
            symbol: The trading pair to check.

        Returns:
            Tuple of (is_clear, reason string).
        """
        state = self.grids[symbol]
        return should_grid_buy(
            symbol=symbol,
            news_feed=self.news_feed,
            last_pause_time=state.last_pause_time,
            pause_threshold=self.grid_config.sentiment_pause_threshold,
            lookback_minutes=self.grid_config.sentiment_lookback_minutes,
            resume_after_clear_hours=self.grid_config.resume_after_clear_hours,
        )

    def get_grid_state(self) -> Dict:
        """Return combined state summary across all symbols plus per-symbol breakdown.

        Returns:
            Dict with aggregate totals and 'per_symbol' dict keyed by symbol.
        """
        per_symbol: Dict[str, Dict] = {}
        for symbol, state in self.grids.items():
            per_symbol[symbol] = {
                "active_buy_orders": len(state.buy_orders),
                "active_sell_orders": len(state.sell_orders),
                "completed_cycles": state.completed_cycles,
                "realized_pnl": state.realized_pnl,
                "total_fees": state.total_fees,
                "is_buy_paused": state.last_pause_time is not None,
                "is_extension_halted": state.extension_active,
                "current_range": state.current_range,
            }

        total_buy_orders = sum(len(s.buy_orders) for s in self.grids.values())
        total_sell_orders = sum(len(s.sell_orders) for s in self.grids.values())
        total_cycles = sum(s.completed_cycles for s in self.grids.values())
        total_pnl = sum(s.realized_pnl for s in self.grids.values())
        total_fees_sum = sum(s.total_fees for s in self.grids.values())
        is_any_paused = any(s.last_pause_time is not None for s in self.grids.values())
        is_any_halted = any(s.extension_active for s in self.grids.values())

        return {
            "active_buy_orders": total_buy_orders,
            "active_sell_orders": total_sell_orders,
            "completed_cycles": total_cycles,
            "realized_pnl": total_pnl,
            "total_fees": total_fees_sum,
            "is_buy_paused": is_any_paused,
            "is_extension_halted": is_any_halted,
            "per_symbol": per_symbol,
        }

    async def _check_for_fills(self) -> None:
        """Poll all active orders across all symbols and process fills."""
        for symbol, state in self.grids.items():
            await self._check_fills_for_symbol(symbol, state)

    async def _check_fills_for_symbol(
        self, symbol: str, state: SingleGridState
    ) -> None:
        """Poll active orders for one symbol and process any fills.

        Args:
            symbol: The trading pair.
            state: The SingleGridState for this symbol.
        """
        filled_ids = []
        for order_id, meta in list(state.active_orders.items()):
            try:
                order_status = self.exchange.get_order(order_id)
                is_filled = order_status["status"] == "filled"
            except KeyError:
                filled_ids.append(order_id)
                continue
            except Exception as exc:
                logger.warning(
                    "Error polling order %s (%s): %s", order_id, symbol, exc
                )
                continue

            if is_filled:
                filled_ids.append(order_id)
                side = meta["side"]
                if side == "buy":
                    level = meta["level"]
                    if level in state.buy_orders:
                        del state.buy_orders[level]
                    await self.handle_buy_fill(order_id, meta)
                elif side == "sell":
                    level = meta["level"]
                    if level in state.sell_orders:
                        del state.sell_orders[level]
                    await self.handle_sell_fill(order_id, meta)

        for order_id in filled_ids:
            state.active_orders.pop(order_id, None)

    async def _check_daily_recalibration(self) -> None:
        """Trigger recalibration for any symbol that hasn't been calibrated today."""
        recalibration_hour = self.grid_config.recalibration_hour_utc
        now_utc = datetime.now(tz=timezone.utc)
        today_str = now_utc.date().isoformat()
        is_recalibration_time = now_utc.hour == recalibration_hour

        if not is_recalibration_time:
            return

        for symbol, state in self.grids.items():
            already_calibrated = state.last_calibration_date == today_str
            if not already_calibrated:
                logger.info("Daily grid recalibration triggered for %s", symbol)
                await self.recalibrate(symbol)

    async def _cancel_all_buy_orders(self, symbol: str) -> None:
        """Cancel all pending buy orders for one symbol.

        Args:
            symbol: The trading pair.
        """
        state = self.grids[symbol]
        for level, order_id in list(state.buy_orders.items()):
            try:
                self.exchange.cancel_order(order_id)
            except Exception as exc:
                logger.warning(
                    "Failed to cancel buy order %s (%s): %s", order_id, symbol, exc
                )
            state.active_orders.pop(order_id, None)
        state.buy_orders = {}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _build_grid_levels(
    current_price: float,
    levels: int,
    spacing_pct: float,
) -> List[float]:
    """Build buy-side grid level prices, closest to farthest below current price.

    Level 0 is one spacing below current, level (levels//2 - 1) is farthest down.

    Args:
        current_price: Current market price.
        levels: Total grid levels (buy + sell combined).
        spacing_pct: Fractional price spacing between adjacent levels.

    Returns:
        List of buy-side prices, length == levels // 2.
    """
    half = levels // 2
    result = []
    for i in range(half):
        level_price = current_price * (1.0 - (i + 1) * spacing_pct)
        result.append(level_price)
    return result


def _compute_per_level_dollars(equity: float, levels: int) -> float:
    """Compute dollar allocation per grid level.

    Args:
        equity: Total equity for this symbol's grid.
        levels: Number of grid levels (full grid, buy + sell).

    Returns:
        Dollar amount per level.
    """
    if levels <= 0:
        return 0.0
    return equity / levels


def _ranges_overlap(
    lower_a: float,
    upper_a: float,
    lower_b: float,
    upper_b: float,
) -> bool:
    """Return True if [lower_a, upper_a] and [lower_b, upper_b] share any prices.

    Args:
        lower_a: Lower bound of range A.
        upper_a: Upper bound of range A.
        lower_b: Lower bound of range B.
        upper_b: Upper bound of range B.

    Returns:
        True if the ranges overlap or touch at a boundary.
    """
    return lower_a <= upper_b and lower_b <= upper_a
