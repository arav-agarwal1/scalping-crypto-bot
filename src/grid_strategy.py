"""Regime-gated mean-reversion execution engine (multi-symbol).

This module replaces the always-on Bollinger-band grid.  Each configured symbol
is traded as a discrete, long-only mean-reversion position:

- Entries fire only in a confirmed RANGE regime (see src/regime_detector.py)
  when the latest close dips below the lower Bollinger band with oversold RSI.
- Size is set by quarter-Kelly via the portfolio risk overlay (src/risk.py).
- Each position exits on a return to the middle band (take-profit), a 1.5x ATR
  hard stop, or a bar-count time stop.
- A portfolio circuit breaker halts new entries when equity falls to 95% of the
  rolling peak and starts a cooldown.

All entries and take-profits are placed as maker (post-only) limit orders; the
ATR stop is a stop-limit order.  Concurrency is capped both per symbol and across
the whole portfolio.  The class name and the `run()` entry point are preserved so
the existing run.py wiring continues to construct it as the grid coroutine.
"""

import asyncio
import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import pandas as pd

from src.config import Config
from src.indicators import calculate_atr
from src.indicators import rsi
from src.ledger import Ledger
from src.metrics import max_drawdown
from src.metrics import realized_pnl
from src.metrics import time_in_market_pct
from src.metrics import unrealized_pnl
from src.metrics import win_rate
from src.notifier import Notifier
from src.regime_detector import MarketRegime
from src.regime_detector import RegimeDetector
from src.risk import PortfolioRiskManager
from src.signals import _bollinger_bands
from src.signals import generate_mean_reversion_signal

logger = logging.getLogger(__name__)

_POLL_INTERVAL_SECONDS = 60.0
_STOP_LIMIT_OFFSET = 0.998
_TIME_STOP_SELL_OFFSET = 0.999
_NEUTRAL_RSI = 50.0


class SymbolPositionState:
    """Per-symbol mean-reversion state: regime, open lots, and pending entries."""

    symbol: str
    detector: RegimeDetector
    current_regime: MarketRegime
    open_positions: List[Dict]
    pending_entries: List[Dict]
    last_bar_time: Optional[int]
    realized_pnl: float
    total_fees: float
    completed_trades: int

    def __init__(self, symbol: str, detector: RegimeDetector) -> None:
        """Initialise empty state for one symbol.

        Args:
            symbol: Trading pair, e.g. 'ETH-USD'.
            detector: The per-symbol regime detector instance.
        """
        self.symbol = symbol
        self.detector = detector
        self.current_regime = MarketRegime.UNCERTAIN
        self.open_positions = []
        self.pending_entries = []
        self.last_bar_time = None
        self.realized_pnl = 0.0
        self.total_fees = 0.0
        self.completed_trades = 0


class GridStrategy:
    """Regime-gated mean-reversion engine across multiple symbols.

    Despite the historical name, this no longer runs a price grid — it manages
    one or more discrete mean-reversion positions per symbol, gated by the
    market regime and governed by the portfolio risk overlay.
    """

    def __init__(
        self,
        config: Config,
        exchange,
        news_feed,
        ledger: Ledger,
        notifier: Notifier,
        portfolio_risk: PortfolioRiskManager,
    ) -> None:
        """Initialise the engine and a per-symbol regime detector.

        Args:
            config: Bot configuration.
            exchange: Exchange with candle, price, balance, and order methods.
            news_feed: NewsFeed (retained for compatibility; not gated on here).
            ledger: Ledger for recording trades and regime snapshots.
            notifier: Notifier for Discord alerts.
            portfolio_risk: Portfolio risk overlay (Kelly sizing + circuit breaker).
        """
        self.config = config
        self.exchange = exchange
        self.news_feed = news_feed
        self.ledger = ledger
        self.notifier = notifier
        self.portfolio_risk = portfolio_risk
        self.mr_config = config.strategy.mean_reversion
        self.regime_config = config.strategy.regime

        self.symbols: List[str] = [alloc.symbol for alloc in config.strategy.grid.symbols]
        self.states: Dict[str, SymbolPositionState] = {}
        for symbol in self.symbols:
            detector = RegimeDetector.from_config(self.regime_config)
            self.states[symbol] = SymbolPositionState(symbol=symbol, detector=detector)

        self.peak_equity: float = config.paper_starting_equity
        self.is_halted: bool = False
        self._last_summary_date: Optional[datetime] = None

    async def run(self) -> None:
        """Main loop — updates equity/breaker, processes each symbol, sends summaries.

        Runs until cancelled.
        """
        logger.info("Mean-reversion engine started: symbols=%s", self.symbols)
        await self.notifier.notify_info(
            f"Regime-gated mean-reversion engine online — {len(self.symbols)} symbols: "
            f"{', '.join(self.symbols)}"
        )

        try:
            while True:
                await asyncio.sleep(_POLL_INTERVAL_SECONDS)
                now = datetime.now(tz=timezone.utc)
                self._update_peak_and_breaker(now)

                for symbol in self.symbols:
                    try:
                        await self._process_symbol(symbol, now)
                    except Exception as exc:
                        logger.error("MR: error processing %s: %s", symbol, exc)

                await self._maybe_send_daily_summary(now)
        except asyncio.CancelledError:
            logger.info("Mean-reversion engine cancelled cleanly")
            raise

    # -----------------------------------------------------------------------
    # Per-symbol pipeline
    # -----------------------------------------------------------------------

    async def _process_symbol(self, symbol: str, now: datetime) -> None:
        """Run the full per-symbol pipeline for one poll iteration.

        Args:
            symbol: The trading pair to process.
            now: Current UTC time.
        """
        window = self._fetch_window(symbol)
        if window is None:
            return

        highs, lows, closes, latest_bar_time = window
        state = self.states[symbol]
        is_new_bar = state.last_bar_time is None or latest_bar_time != state.last_bar_time

        self._update_regime(symbol, highs, lows, closes, is_new_bar)
        await self._manage_pending_entries(symbol, now)
        await self._manage_open_positions(symbol, now, is_new_bar)

        if is_new_bar:
            await self._try_enter(symbol, now, highs, lows, closes)
        state.last_bar_time = latest_bar_time

    def _fetch_window(
        self, symbol: str
    ) -> Optional[Tuple[List[float], List[float], List[float], int]]:
        """Fetch the rolling entry-timeframe candle window for a symbol.

        Args:
            symbol: The trading pair.

        Returns:
            (highs, lows, closes, latest_bar_time) or None when unavailable.
        """
        try:
            candles_df = self.exchange.get_recent_candles(
                symbol,
                self.mr_config.entry_granularity_seconds,
                self.mr_config.candle_lookback,
            )
        except Exception as exc:
            logger.warning("MR: failed to fetch candles for %s: %s", symbol, exc)
            return None

        no_candles = len(candles_df) == 0
        if no_candles:
            return None

        candles_df = candles_df.sort_values("time").reset_index(drop=True)
        highs = [float(value) for value in candles_df["high"].tolist()]
        lows = [float(value) for value in candles_df["low"].tolist()]
        closes = [float(value) for value in candles_df["close"].tolist()]
        latest_bar_time = int(candles_df["time"].iloc[-1])
        return highs, lows, closes, latest_bar_time

    def _update_regime(
        self,
        symbol: str,
        highs: List[float],
        lows: List[float],
        closes: List[float],
        is_new_bar: bool,
    ) -> MarketRegime:
        """Classify and confirm the regime, recording a snapshot on each new bar.

        Args:
            symbol: The trading pair.
            highs: Bar highs.
            lows: Bar lows.
            closes: Bar closes.
            is_new_bar: Whether a new candle has closed since the last poll.

        Returns:
            The confirmed MarketRegime.
        """
        state = self.states[symbol]
        proposed = state.detector.classify(highs, lows, closes)
        confirmed = state.detector.confirm_regime(proposed)
        state.current_regime = confirmed

        if is_new_bar:
            metrics = state.detector.last_metrics
            self.ledger.record_regime_snapshot(
                symbol=symbol,
                regime=confirmed.value,
                adx=metrics["adx"],
                hurst=metrics["hurst"],
                bb_width=metrics["bb_width"],
            )
        return confirmed

    # -----------------------------------------------------------------------
    # Entry
    # -----------------------------------------------------------------------

    async def _try_enter(
        self,
        symbol: str,
        now: datetime,
        highs: List[float],
        lows: List[float],
        closes: List[float],
    ) -> None:
        """Evaluate the entry gates and signal, placing a maker buy when clear.

        Args:
            symbol: The trading pair.
            now: Current UTC time.
            highs: Bar highs.
            lows: Bar lows.
            closes: Bar closes.
        """
        equity = self._compute_equity()
        gates_pass = self._entry_gates_pass(symbol, equity, now)
        if not gates_pass:
            return

        state = self.states[symbol]
        rsi_value = self._compute_rsi(closes)
        atr_value = self._compute_atr(highs, lows, closes)
        signal = generate_mean_reversion_signal(
            state.current_regime, closes, rsi_value, atr_value, None, self.mr_config
        )

        is_buy = signal.action == "buy"
        if not is_buy:
            return

        await self._place_entry(symbol, signal, equity, atr_value, now)

    def _entry_gates_pass(self, symbol: str, equity: float, now: datetime) -> bool:
        """Check every portfolio/regime gate that must hold before a new entry.

        Args:
            symbol: The trading pair.
            equity: Current total equity.
            now: Current UTC time.

        Returns:
            True only when all gates allow a new entry.
        """
        state = self.states[symbol]

        regime_is_range = state.current_regime == MarketRegime.RANGE
        if not regime_is_range:
            return False

        breaker_tripped = self.portfolio_risk.check_circuit_breaker(equity, self.peak_equity)
        if breaker_tripped:
            return False

        in_cooldown = self.portfolio_risk.is_in_cooldown(now)
        if in_cooldown:
            return False

        under_global_cap = self._open_position_count() < self.mr_config.max_concurrent_positions
        if not under_global_cap:
            return False

        lots_for_symbol = len(state.open_positions) + len(state.pending_entries)
        under_symbol_cap = lots_for_symbol < self.mr_config.max_entries_per_symbol
        if not under_symbol_cap:
            return False

        return True

    async def _place_entry(
        self,
        symbol: str,
        signal,
        equity: float,
        atr_value: float,
        now: datetime,
    ) -> None:
        """Size and place a maker limit buy for a confirmed entry signal.

        Args:
            symbol: The trading pair.
            signal: The MeanReversionSignal (action == "buy").
            equity: Current total equity.
            atr_value: The ATR used for the later stop, carried on the pending entry.
            now: Current UTC time.
        """
        win_rate_estimate, reward_risk_estimate = self.portfolio_risk.blended_kelly_inputs(
            self._closed_mr_trades()
        )
        kelly_fraction = self.portfolio_risk.quarter_kelly_fraction(
            win_rate_estimate, reward_risk_estimate
        )

        no_edge = kelly_fraction <= 0.0
        if no_edge:
            return

        try:
            current_price = self.exchange.get_latest_price(symbol)
        except Exception as exc:
            logger.warning("MR: no price for entry on %s: %s", symbol, exc)
            return

        limit_price = min(signal.limit_price, current_price)
        size = self.portfolio_risk.position_size(equity, kelly_fraction, limit_price)

        size_too_small = size <= 0.0
        if size_too_small:
            return

        order_id = self.exchange.place_limit_buy(symbol, size, limit_price, post_only=True)
        pending_entry = {
            "order_id": order_id,
            "size": size,
            "limit_price": limit_price,
            "placed_time": now,
            "atr_value": atr_value,
        }
        self.states[symbol].pending_entries.append(pending_entry)
        logger.info(
            "MR_ENTRY symbol=%s size=%.8f limit=%.4f kelly=%.4f",
            symbol,
            size,
            limit_price,
            kelly_fraction,
        )

    async def _manage_pending_entries(self, symbol: str, now: datetime) -> None:
        """Poll resting entry orders; open a position on fill, cancel out of regime.

        Args:
            symbol: The trading pair.
            now: Current UTC time.
        """
        state = self.states[symbol]
        still_pending: List[Dict] = []
        for pending in state.pending_entries:
            order_id = pending["order_id"]
            order_status = self._poll_order(order_id)

            order_missing = order_status is None
            if order_missing:
                continue

            is_filled = order_status["status"] == "filled"
            if is_filled:
                await self._open_position_from_fill(symbol, pending, order_status, now)
                continue

            regime_left_range = state.current_regime != MarketRegime.RANGE
            if regime_left_range:
                self._cancel_order_safe(order_id)
            else:
                still_pending.append(pending)
        state.pending_entries = still_pending

    async def _open_position_from_fill(
        self,
        symbol: str,
        pending: Dict,
        order_status: Dict,
        now: datetime,
    ) -> None:
        """Record an open trade and place the paired take-profit and ATR stop.

        Args:
            symbol: The trading pair.
            pending: The pending-entry dict that filled.
            order_status: The filled order's status dict.
            now: Current UTC time.
        """
        state = self.states[symbol]
        entry_price = float(order_status.get("average_filled_price", pending["limit_price"]))
        size = float(order_status.get("filled_size", pending["size"]))
        default_fee = entry_price * size * self.config.paper_maker_fee_pct
        entry_fee = float(order_status.get("fee", default_fee))
        atr_value = pending["atr_value"]

        target_price, stop_price = self._exit_levels(symbol, entry_price, atr_value)

        trade_id = self.ledger.insert_trade_open(
            symbol=symbol,
            mode=self.config.mode,
            entry_time=now,
            entry_price=entry_price,
            entry_order_id=pending["order_id"],
            size=size,
            tp_price=target_price,
            sl_price=stop_price,
            signal_reasons={"mr_entry": True},
            strategy="mr",
        )

        tp_order_id = self.exchange.place_limit_sell(symbol, size, target_price, post_only=True)
        stop_limit_price = stop_price * _STOP_LIMIT_OFFSET
        stop_order_id = self.exchange.place_stop_limit_sell(
            symbol, size, stop_price, stop_limit_price
        )

        position = {
            "entry_order_id": pending["order_id"],
            "entry_price": entry_price,
            "size": size,
            "entry_time": now,
            "bars_held": 0,
            "tp_order_id": tp_order_id,
            "stop_order_id": stop_order_id,
            "target_price": target_price,
            "stop_price": stop_price,
            "trade_id": trade_id,
            "entry_fee": entry_fee,
        }
        state.open_positions.append(position)

        await self.notifier.notify_trade_open({
            "symbol": symbol,
            "entry_price": entry_price,
            "size": size,
            "tp_price": target_price,
            "sl_price": stop_price,
            "mode": self.config.mode,
        })
        logger.info(
            "MR_OPEN symbol=%s entry=%.4f size=%.8f tp=%.4f stop=%.4f",
            symbol,
            entry_price,
            size,
            target_price,
            stop_price,
        )

    def _exit_levels(
        self, symbol: str, entry_price: float, atr_value: float
    ) -> Tuple[float, float]:
        """Compute the take-profit (middle band) and ATR stop for a new position.

        Args:
            symbol: The trading pair.
            entry_price: The entry fill price.
            atr_value: The ATR at signal time.

        Returns:
            (target_price, stop_price).
        """
        window = self._fetch_window(symbol)
        if window is None:
            target_price = entry_price
        else:
            _highs, _lows, closes, _bar_time = window
            _lower, middle_band, _upper = _bollinger_bands(
                closes, self.mr_config.bb_period, self.mr_config.bb_std
            )
            target_price = middle_band

        stop_price = self.portfolio_risk.atr_stop_price(
            entry_price, atr_value, self.mr_config.atr_stop_multiplier
        )
        return target_price, stop_price

    # -----------------------------------------------------------------------
    # Exit
    # -----------------------------------------------------------------------

    async def _manage_open_positions(
        self, symbol: str, now: datetime, is_new_bar: bool
    ) -> None:
        """Advance bar counts and check every open position for an exit.

        Args:
            symbol: The trading pair.
            now: Current UTC time.
            is_new_bar: Whether a new candle has closed since the last poll.
        """
        state = self.states[symbol]
        surviving: List[Dict] = []
        for position in state.open_positions:
            if is_new_bar:
                position["bars_held"] = position["bars_held"] + 1

            was_closed = await self._check_position_exit(symbol, position, now)
            if not was_closed:
                surviving.append(position)
        state.open_positions = surviving

    async def _check_position_exit(
        self, symbol: str, position: Dict, now: datetime
    ) -> bool:
        """Check the take-profit, ATR stop, and time stop for one position.

        Args:
            symbol: The trading pair.
            position: The open-position dict.
            now: Current UTC time.

        Returns:
            True when the position was closed this call.
        """
        tp_filled = self._order_is_filled(position["tp_order_id"])
        if tp_filled:
            self._cancel_order_safe(position["stop_order_id"])
            await self._finalize_exit(symbol, position, position["target_price"], "tp", now, True)
            return True

        stop_filled = self._order_is_filled(position["stop_order_id"])
        if stop_filled:
            self._cancel_order_safe(position["tp_order_id"])
            await self._finalize_exit(symbol, position, position["stop_price"], "stop", now, False)
            return True

        time_stop_hit = position["bars_held"] >= self.mr_config.time_stop_bars
        if time_stop_hit:
            await self._time_stop_exit(symbol, position, now)
            return True

        return False

    async def _time_stop_exit(self, symbol: str, position: Dict, now: datetime) -> None:
        """Cancel resting exits and flatten a position that overstayed its time stop.

        Args:
            symbol: The trading pair.
            position: The open-position dict.
            now: Current UTC time.
        """
        self._cancel_order_safe(position["tp_order_id"])
        self._cancel_order_safe(position["stop_order_id"])

        try:
            current_price = self.exchange.get_latest_price(symbol)
        except Exception:
            current_price = position["entry_price"]

        sell_limit = current_price * _TIME_STOP_SELL_OFFSET
        self.exchange.place_limit_sell(symbol, position["size"], sell_limit, post_only=False)
        await self._finalize_exit(symbol, position, current_price, "time_stop", now, False)

    async def _finalize_exit(
        self,
        symbol: str,
        position: Dict,
        exit_price: float,
        reason: str,
        now: datetime,
        maker_exit: bool,
    ) -> None:
        """Book PnL/fees, update the ledger, and notify on a closed position.

        Args:
            symbol: The trading pair.
            position: The open-position dict being closed.
            exit_price: The price at which the position is booked out.
            reason: Exit reason ('tp', 'stop', 'time_stop').
            now: Current UTC time.
            maker_exit: True when the exit earned the maker fee (take-profit).
        """
        state = self.states[symbol]
        size = position["size"]
        entry_price = position["entry_price"]
        entry_fee = position["entry_fee"]

        if maker_exit:
            exit_fee_rate = self.config.paper_maker_fee_pct
        else:
            exit_fee_rate = self.config.paper_taker_fee_pct

        exit_fee = exit_price * size * exit_fee_rate
        total_fees = entry_fee + exit_fee
        gross_pnl = (exit_price - entry_price) * size
        net_pnl = gross_pnl - total_fees

        self.ledger.update_trade_close(
            trade_id=position["trade_id"],
            exit_time=now,
            exit_price=exit_price,
            exit_reason=reason,
            fees_paid=total_fees,
            pnl=net_pnl,
        )

        state.realized_pnl = state.realized_pnl + net_pnl
        state.total_fees = state.total_fees + total_fees
        state.completed_trades = state.completed_trades + 1

        await self.notifier.notify_trade_close({
            "symbol": symbol,
            "exit_price": exit_price,
            "pnl": net_pnl,
            "exit_reason": reason,
            "fees_paid": total_fees,
            "mode": self.config.mode,
        })
        logger.info(
            "MR_CLOSE symbol=%s reason=%s exit=%.4f net_pnl=%.4f",
            symbol,
            reason,
            exit_price,
            net_pnl,
        )

    # -----------------------------------------------------------------------
    # Portfolio breaker / equity
    # -----------------------------------------------------------------------

    def _update_peak_and_breaker(self, now: datetime) -> float:
        """Update the rolling equity peak and trip the circuit breaker if needed.

        Args:
            now: Current UTC time.

        Returns:
            The current total equity.
        """
        equity = self._compute_equity()
        is_new_high = equity > self.peak_equity
        if is_new_high:
            self.peak_equity = equity

        breaker_tripped = self.portfolio_risk.check_circuit_breaker(equity, self.peak_equity)
        if breaker_tripped:
            was_halted = self.is_halted
            self.is_halted = True
            self.portfolio_risk.start_cooldown(now)
            if not was_halted:
                logger.warning(
                    "MR: circuit breaker tripped — equity=%.2f peak=%.2f",
                    equity,
                    self.peak_equity,
                )
        else:
            self.is_halted = False
        return equity

    def _compute_equity(self) -> float:
        """Compute total equity as USD plus the market value of all holdings.

        Returns:
            Total equity in quote currency.
        """
        usd_balance = self.exchange.get_balance("USD")
        holdings_value = 0.0
        for symbol in self.symbols:
            base_currency = symbol.split("-")[0]
            base_balance = self.exchange.get_balance(base_currency)
            has_position = base_balance > 0.0
            if not has_position:
                continue
            try:
                price = self.exchange.get_latest_price(symbol)
            except Exception:
                continue
            holdings_value = holdings_value + base_balance * price
        total_equity = usd_balance + holdings_value
        return total_equity

    def _open_position_count(self) -> int:
        """Count open positions across all symbols.

        Returns:
            The total number of open positions in the portfolio.
        """
        total = 0
        for state in self.states.values():
            total = total + len(state.open_positions)
        return total

    # -----------------------------------------------------------------------
    # Indicator helpers
    # -----------------------------------------------------------------------

    def _compute_rsi(self, closes: List[float]) -> float:
        """Return the latest RSI for the close series, or a neutral 50 when undefined.

        Args:
            closes: Close prices, oldest to newest.

        Returns:
            The latest RSI value.
        """
        series = pd.Series(closes)
        rsi_series = rsi(series, period=self.mr_config.rsi_period)
        latest_value = rsi_series.iloc[-1]
        is_undefined = pd.isna(latest_value)
        if is_undefined:
            return _NEUTRAL_RSI
        return float(latest_value)

    def _compute_atr(
        self, highs: List[float], lows: List[float], closes: List[float]
    ) -> float:
        """Return the latest ATR for the candle window.

        Args:
            highs: Bar highs.
            lows: Bar lows.
            closes: Bar closes.

        Returns:
            The latest ATR value.
        """
        return calculate_atr(highs, lows, closes, period=self.mr_config.atr_period)

    # -----------------------------------------------------------------------
    # Order polling helpers
    # -----------------------------------------------------------------------

    def _poll_order(self, order_id: str) -> Optional[Dict]:
        """Fetch an order's status, returning None when it cannot be read.

        Args:
            order_id: The order ID to poll.

        Returns:
            The order status dict, or None on a missing/erroring order.
        """
        try:
            return self.exchange.get_order(order_id)
        except KeyError:
            return None
        except Exception as exc:
            logger.warning("MR: error polling order %s: %s", order_id, exc)
            return None

    def _order_is_filled(self, order_id: Optional[str]) -> bool:
        """Return True when an order exists and is filled.

        Args:
            order_id: The order ID, or None.

        Returns:
            True only when the order is present and its status is 'filled'.
        """
        if order_id is None:
            return False
        order_status = self._poll_order(order_id)
        if order_status is None:
            return False
        is_filled = order_status["status"] == "filled"
        return is_filled

    def _cancel_order_safe(self, order_id: Optional[str]) -> None:
        """Cancel an order, swallowing errors so management never crashes.

        Args:
            order_id: The order ID, or None.
        """
        if order_id is None:
            return
        try:
            self.exchange.cancel_order(order_id)
        except Exception as exc:
            logger.warning("MR: failed to cancel order %s: %s", order_id, exc)

    def _closed_mr_trades(self) -> List[Dict]:
        """Return closed mean-reversion trades for the current mode.

        Returns:
            List of closed (pnl is not None) trade dicts with strategy='mr'.
        """
        trades = self.ledger.get_trades_by_strategy("mr", mode=self.config.mode)
        return [trade for trade in trades if trade.get("pnl") is not None]

    # -----------------------------------------------------------------------
    # Reporting
    # -----------------------------------------------------------------------

    async def _maybe_send_daily_summary(self, now: datetime) -> None:
        """Send one daily summary at the first poll of each new UTC day.

        Args:
            now: Current UTC time.
        """
        today = now.date()
        if self._last_summary_date is None:
            self._last_summary_date = today
            return

        same_day = today == self._last_summary_date
        if same_day:
            return

        self._last_summary_date = today
        await self._send_daily_summary(now)

    async def _send_daily_summary(self, now: datetime) -> None:
        """Build and post the daily metrics summary for the mean-reversion book.

        Args:
            now: Current UTC time.
        """
        mr_trades = self.ledger.get_trades_by_strategy("mr", mode=self.config.mode)
        current_prices = self._current_prices()
        regimes = {symbol: self.states[symbol].current_regime.value for symbol in self.symbols}
        window_start = now - timedelta(days=1)

        closed_count = len([t for t in mr_trades if t.get("pnl") is not None])
        summary_metrics = {
            "trade_count": closed_count,
            "total_return": realized_pnl(mr_trades),
            "win_rate": win_rate(mr_trades),
            "max_drawdown": max_drawdown(mr_trades),
            "realized_pnl": realized_pnl(mr_trades),
            "unrealized_pnl": unrealized_pnl(mr_trades, current_prices),
            "time_in_market_pct": time_in_market_pct(mr_trades, window_start, now),
            "regimes": regimes,
            "peak_equity": self.peak_equity,
        }
        await self.notifier.notify_daily_summary(now.date().isoformat(), summary_metrics)

    def _current_prices(self) -> Dict[str, float]:
        """Return the latest price for each symbol, skipping unavailable ones.

        Returns:
            Mapping of symbol to latest price.
        """
        prices: Dict[str, float] = {}
        for symbol in self.symbols:
            try:
                prices[symbol] = self.exchange.get_latest_price(symbol)
            except Exception:
                continue
        return prices

    def get_strategy_state(self) -> Dict:
        """Return an aggregate + per-symbol snapshot of engine state.

        Returns:
            Dict with totals and a 'per_symbol' breakdown.
        """
        per_symbol: Dict[str, Dict] = {}
        for symbol, state in self.states.items():
            per_symbol[symbol] = {
                "regime": state.current_regime.value,
                "open_positions": len(state.open_positions),
                "pending_entries": len(state.pending_entries),
                "completed_trades": state.completed_trades,
                "realized_pnl": state.realized_pnl,
                "total_fees": state.total_fees,
            }

        total_open = sum(len(state.open_positions) for state in self.states.values())
        total_realized = sum(state.realized_pnl for state in self.states.values())
        return {
            "open_positions": total_open,
            "realized_pnl": total_realized,
            "peak_equity": self.peak_equity,
            "is_halted": self.is_halted,
            "per_symbol": per_symbol,
        }
