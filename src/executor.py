"""Order lifecycle management.

The Executor class manages the full scalping trade lifecycle: entry → OCO → exit.
The OCO trailing-stop logic is scalping-only; DCA and Grid orders bypass it via
the standalone helper methods place_market_buy, place_grid_buy, place_grid_sell.

Order types: this module only ever places limit and stop-limit orders — never
market orders.  Resting orders (the take-profit) are submitted post_only=True so
they earn the maker fee; orders that must fill immediately (the marketable entry
and the emergency flatten) are submitted post_only=False so the exchange does not
reject them for crossing the spread.
"""

import asyncio
import logging
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import Optional
from typing import Tuple

from src.config import Config
from src.ledger import Ledger
from src.notifier import Notifier
from src.risk import RiskManager

logger = logging.getLogger(__name__)

_ORDER_POLL_INTERVAL_SECONDS = 1.0
_ENTRY_TIMEOUT_SECONDS = 60.0


class Executor:
    """Manages the full lifecycle of a single trade: entry → OCO → exit."""

    def __init__(
        self,
        config: Config,
        exchange,
        ledger: Ledger,
        risk_manager: RiskManager,
        notifier: Notifier,
    ) -> None:
        """Initialize the executor.

        Args:
            config: Bot configuration.
            exchange: CoinbaseExchange or PaperExchange instance.
            ledger: Ledger instance for recording trades.
            risk_manager: RiskManager for recording position changes.
            notifier: Notifier for Discord alerts.
        """
        self.config = config
        self.exchange = exchange
        self.ledger = ledger
        self.risk_manager = risk_manager
        self.notifier = notifier
        self._current_trade_id: Optional[int] = None
        self._position_open = False

    def has_open_position(self) -> bool:
        """Return True if a position is currently open.

        Returns:
            True if the executor is managing an active position.
        """
        return self._position_open

    async def open_and_manage_position(
        self,
        symbol: str,
        data_feed,
        signal_reasons: Dict,
    ) -> None:
        """Open a long position and manage it until TP, SL, or error.

        Flow:
        1. Compute entry price and position size.
        2. Write intent to ledger before sending order.
        3. Place limit buy, wait for fill (max 60s).
        4. Place TP limit sell and SL stop-limit simultaneously.
        5. Poll until one fills; cancel the other.
        6. Apply trailing stop logic.
        7. Update ledger and notify Discord on exit.

        Args:
            symbol: Trading pair.
            data_feed: DataFeed for current price.
            signal_reasons: Dict from should_enter_long for the ledger.
        """
        current_price = data_feed.get_latest_price(symbol)
        entry_price = _compute_entry_price(current_price)
        stop_price = entry_price * (1.0 - self.config.stop_loss_pct)
        tp_price = entry_price * (1.0 + self.config.take_profit_pct)
        sl_limit_price = stop_price * 0.998

        equity = self.exchange.get_balance("USD")
        size = self.risk_manager.calculate_position_size(equity, entry_price, stop_price)

        if size <= 0.0:
            logger.warning("Computed size <= 0 for %s, skipping entry", symbol)
            return

        trade_id = self.ledger.insert_trade_open(
            symbol=symbol,
            mode=self.config.mode,
            entry_time=datetime.now(tz=timezone.utc),
            entry_price=entry_price,
            entry_order_id="pending",
            size=size,
            tp_price=tp_price,
            sl_price=stop_price,
            signal_reasons=signal_reasons,
        )
        self._current_trade_id = trade_id

        # Marketable entry must fill, so it is not post-only (taker acceptable).
        entry_order_id = self.exchange.place_limit_buy(symbol, size, entry_price, post_only=False)
        self._position_open = True
        self.risk_manager.record_trade_open()

        await self.notifier.notify_trade_open({
            "symbol": symbol,
            "entry_price": entry_price,
            "size": size,
            "tp_price": tp_price,
            "sl_price": stop_price,
            "mode": self.config.mode,
        })

        entry_fill = await self._wait_for_fill(entry_order_id, _ENTRY_TIMEOUT_SECONDS)
        if entry_fill is None:
            self.exchange.cancel_order(entry_order_id)
            self._position_open = False
            self.risk_manager.record_trade_close(pnl=0.0)
            self._current_trade_id = None
            logger.warning("Entry order %s timed out, cancelled", entry_order_id)
            return

        actual_entry_price = entry_fill["average_filled_price"]
        entry_fee = entry_fill["fee"]
        logger.info("Entry filled at %.4f for %s", actual_entry_price, symbol)

        # Take-profit rests above the market, so it is post-only to earn the maker fee.
        tp_order_id = self.exchange.place_limit_sell(symbol, size, tp_price, post_only=True)
        sl_order_id = self.exchange.place_stop_limit_sell(symbol, size, stop_price, sl_limit_price)

        trailing_stop_activated = False
        trailing_stop_order_id: Optional[str] = sl_order_id
        exit_price = 0.0
        exit_reason = "unknown"
        exit_fee = 0.0

        try:
            while True:
                await asyncio.sleep(_ORDER_POLL_INTERVAL_SECONDS)

                current_price = data_feed.get_latest_price(symbol)
                activation_price = actual_entry_price * (1.0 + self.config.trailing_activation_pct)
                trailing_activated_now = current_price >= activation_price

                if trailing_activated_now and not trailing_stop_activated:
                    trailing_stop_activated = True
                    self.exchange.cancel_order(trailing_stop_order_id)
                    new_sl_stop = actual_entry_price * 1.0005
                    new_sl_limit = new_sl_stop * 0.998
                    trailing_stop_order_id = self.exchange.place_stop_limit_sell(
                        symbol, size, new_sl_stop, new_sl_limit
                    )
                    logger.info(
                        "Trailing stop activated for %s: new stop=%.4f",
                        symbol,
                        new_sl_stop,
                    )

                tp_order = self.exchange.get_order(tp_order_id)
                sl_order = self.exchange.get_order(trailing_stop_order_id)

                tp_filled = tp_order["status"] == "filled"
                sl_filled = sl_order["status"] == "filled"

                if tp_filled:
                    self.exchange.cancel_order(trailing_stop_order_id)
                    exit_price = tp_order["average_filled_price"]
                    exit_fee = entry_fee + tp_order["fee"]
                    exit_reason = "tp"
                    break

                if sl_filled:
                    try:
                        self.exchange.cancel_order(tp_order_id)
                    except Exception:
                        pass
                    exit_price = sl_order["average_filled_price"]
                    exit_fee = entry_fee + sl_order["fee"]
                    if trailing_stop_activated:
                        exit_reason = "trailing_stop"
                    else:
                        exit_reason = "sl"
                    break

        except Exception as exc:
            logger.error("Unrecoverable error in position management: %s", exc)
            exit_reason = "error"
            await self._emergency_flatten(symbol, size)
            await self.notifier.notify_error(
                f"EMERGENCY FLATTEN: {symbol} — {exc}"
            )
            exit_price = data_feed.get_latest_price(symbol)
            exit_fee = entry_fee

        pnl = _compute_pnl(actual_entry_price, exit_price, size, exit_fee)

        self.ledger.update_trade_close(
            trade_id=trade_id,
            exit_time=datetime.now(tz=timezone.utc),
            exit_price=exit_price,
            exit_reason=exit_reason,
            fees_paid=exit_fee,
            pnl=pnl,
        )
        self.risk_manager.record_trade_close(pnl=pnl)
        self._position_open = False
        self._current_trade_id = None

        await self.notifier.notify_trade_close({
            "symbol": symbol,
            "exit_price": exit_price,
            "pnl": pnl,
            "exit_reason": exit_reason,
            "fees_paid": exit_fee,
            "mode": self.config.mode,
        })
        logger.info(
            "Trade closed: %s exit_reason=%s pnl=%.4f",
            symbol,
            exit_reason,
            pnl,
        )

    async def _wait_for_fill(
        self, order_id: str, timeout_seconds: float
    ) -> Optional[Dict]:
        """Poll an order until it fills or the timeout expires.

        Args:
            order_id: The order ID to poll.
            timeout_seconds: Maximum seconds to wait.

        Returns:
            Order status dict if filled, None if timeout or error.
        """
        elapsed = 0.0
        while elapsed < timeout_seconds:
            await asyncio.sleep(_ORDER_POLL_INTERVAL_SECONDS)
            elapsed = elapsed + _ORDER_POLL_INTERVAL_SECONDS
            try:
                order = self.exchange.get_order(order_id)
                if order["status"] == "filled":
                    return order
            except Exception as exc:
                logger.warning("Error polling order %s: %s", order_id, exc)
        return None

    async def _emergency_flatten(self, symbol: str, size: float) -> None:
        """Attempt to close a stuck position with a market sell.

        Logs but does not raise — this is a last-resort recovery.

        Args:
            symbol: Trading pair.
            size: Position size to sell.
        """
        try:
            market_price = 0.0
            sell_limit = market_price * 0.98
            # Emergency exit must fill, so it is not post-only.
            self.exchange.place_limit_sell(symbol, size, sell_limit, post_only=False)
            logger.error("Emergency flatten placed for %s size=%s", symbol, size)
        except Exception as exc:
            logger.error("Emergency flatten FAILED for %s: %s", symbol, exc)


def _compute_entry_price(current_price: float) -> float:
    """Compute the entry limit price as a slight offset above current price.

    Using 0.01% above current price to get priority in the order book
    while still being treated as a limit order.

    Args:
        current_price: Latest mid-price or bid price.

    Returns:
        Entry limit price.
    """
    offset = current_price * 0.0001
    return current_price + offset


def _compute_pnl(
    entry_price: float,
    exit_price: float,
    size: float,
    fees_paid: float,
) -> float:
    """Compute realized PnL for a trade.

    Args:
        entry_price: Fill price on entry.
        exit_price: Fill price on exit.
        size: Position size in base currency.
        fees_paid: Total fees paid for this trade round-trip.

    Returns:
        Net PnL in quote currency.
    """
    gross_pnl = (exit_price - entry_price) * size
    net_pnl = gross_pnl - fees_paid
    return float(net_pnl)
