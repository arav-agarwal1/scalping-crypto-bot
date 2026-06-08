"""Simulated exchange using real live prices. No real orders are sent."""

import asyncio
import logging
import uuid
from typing import Dict
from typing import List
from typing import Optional
from typing import Set
from typing import Tuple

import pandas as pd

from src.config import Config
from src.exchange import CoinbaseExchange

logger = logging.getLogger(__name__)

_SIMULATED_SLIPPAGE_FACTOR = 0.998


class PaperExchange:
    """Simulates order fills against live market data without placing real orders.

    Maintains internal balances and open orders. On every price tick from
    data_feed, pending orders are checked for fill eligibility.
    """

    def __init__(self, config: Config) -> None:
        """Initialize paper exchange with starting balances from config.

        Args:
            config: Bot configuration.
        """
        self.config = config
        self.balance: Dict[str, float] = {"USD": config.paper_starting_equity}
        self.open_orders: Dict[str, Dict] = {}
        self._trade_fills: Dict[str, Dict] = {}
        self._current_prices: Dict[str, float] = {}
        # Live Coinbase client used read-only for market data (prices, candles).
        # No real orders are ever sent through this instance.
        self._coinbase = CoinbaseExchange(config)

    def get_balance(self, currency: str) -> float:
        """Return available balance for the given currency.

        Args:
            currency: Currency code, e.g. 'USD' or 'BTC'.

        Returns:
            Available balance as a float, or 0.0 if currency not held.
        """
        return float(self.balance.get(currency, 0.0))

    def get_orderbook(self, symbol: str, depth: int = 10) -> Dict:
        """Return a mock order book. In paper mode this is populated by data_feed.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            depth: Number of levels per side to return.

        Returns:
            Dict with 'bids' and 'asks' lists of (price, size) tuples.
        """
        current_price = self._get_current_price(symbol)
        bids = []
        asks = []
        for i in range(depth):
            bid_price = current_price * (1.0 - (i + 1) * 0.0001)
            ask_price = current_price * (1.0 + (i + 1) * 0.0001)
            bids.append((bid_price, 1.0))
            asks.append((ask_price, 1.0))
        return {"bids": bids, "asks": asks}

    def get_ticker_price(self, symbol: str) -> float:
        """Return the current mid-market price via the live Coinbase bid/ask endpoint.

        Delegates to CoinbaseExchange.get_ticker_price — never returns stale or empty
        results unlike the candle endpoint which can return nothing for low-volume windows.

        Args:
            symbol: Trading pair.

        Returns:
            Mid-price as float.
        """
        return self._coinbase.get_ticker_price(symbol)

    def get_recent_candles(
        self, symbol: str, granularity_seconds: int, limit: int
    ) -> pd.DataFrame:
        """Return recent candles by delegating to the live Coinbase client.

        Paper mode reads real market data — this is the authoritative way to get
        the current price before the WebSocket data_feed has populated _current_prices.

        Args:
            symbol: Trading pair.
            granularity_seconds: Candle duration in seconds.
            limit: Number of most-recent candles to return.

        Returns:
            DataFrame with columns: time, open, high, low, close, volume.
        """
        return self._coinbase.get_recent_candles(symbol, granularity_seconds, limit)

    def get_daily_candles(self, symbol: str, days: int) -> pd.DataFrame:
        """Fetch daily OHLCV candles by delegating to the live Coinbase client.

        Paper mode reads real market data but never places real orders.  Daily
        candles are used by RangeCalibrator to set the Bollinger Band grid range.

        Args:
            symbol: Trading pair, e.g. 'SOL-USD'.
            days: Number of calendar days to look back from now.

        Returns:
            DataFrame with columns: time, open, high, low, close, volume,
            sorted oldest to newest.
        """
        return self._coinbase.get_daily_candles(symbol, days)

    def place_limit_buy(
        self,
        symbol: str,
        base_size: float,
        limit_price: float,
        post_only: bool = True,
    ) -> str:
        """Record a pending limit buy order.

        The order fills when the live bid crosses the limit price on a tick update.
        Maker fee is applied on fill.  The post_only flag is recorded for parity
        with the live exchange (paper fills assume maker execution regardless).

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            base_size: Quantity to buy in base currency.
            limit_price: Maximum price to pay.
            post_only: Maker-only flag, stored for parity with live trading.

        Returns:
            Simulated order ID string prefixed with 'PAPER-'.
        """
        order_id = "PAPER-" + str(uuid.uuid4())
        order = {
            "order_id": order_id,
            "symbol": symbol,
            "side": "buy",
            "type": "limit",
            "base_size": base_size,
            "limit_price": limit_price,
            "post_only": post_only,
            "status": "open",
            "filled_size": 0.0,
            "average_filled_price": 0.0,
            "fee": 0.0,
        }
        self.open_orders[order_id] = order
        logger.info(
            "Paper limit buy placed: %s %s @ %.4f (order_id=%s)",
            base_size,
            symbol,
            limit_price,
            order_id,
        )
        return order_id

    def place_limit_sell(
        self,
        symbol: str,
        base_size: float,
        limit_price: float,
        post_only: bool = True,
    ) -> str:
        """Record a pending limit sell order.

        The order fills when the live ask falls to the limit price on a tick update.
        Maker fee is applied on fill.  The post_only flag is recorded for parity
        with the live exchange (paper fills assume maker execution regardless).

        Args:
            symbol: Trading pair.
            base_size: Quantity to sell in base currency.
            limit_price: Minimum price to accept.
            post_only: Maker-only flag, stored for parity with live trading.

        Returns:
            Simulated order ID string prefixed with 'PAPER-'.
        """
        order_id = "PAPER-" + str(uuid.uuid4())
        order = {
            "order_id": order_id,
            "symbol": symbol,
            "side": "sell",
            "type": "limit",
            "base_size": base_size,
            "limit_price": limit_price,
            "post_only": post_only,
            "status": "open",
            "filled_size": 0.0,
            "average_filled_price": 0.0,
            "fee": 0.0,
        }
        self.open_orders[order_id] = order
        logger.info(
            "Paper limit sell placed: %s %s @ %.4f (order_id=%s)",
            base_size,
            symbol,
            limit_price,
            order_id,
        )
        return order_id

    def place_stop_limit_sell(
        self,
        symbol: str,
        base_size: float,
        stop_price: float,
        limit_price: float,
    ) -> str:
        """Record a pending stop-limit sell order.

        When the live price drops to stop_price, the order converts to a limit
        sell at limit_price. If the price gaps through limit_price, fill at the
        worse of (limit_price * 0.998) and current_price to simulate slippage.
        Taker fee is applied on fill.

        Args:
            symbol: Trading pair.
            base_size: Quantity to sell.
            stop_price: Price at which the stop triggers.
            limit_price: Limit price after stop triggers.

        Returns:
            Simulated order ID string prefixed with 'PAPER-'.
        """
        order_id = "PAPER-" + str(uuid.uuid4())
        order = {
            "order_id": order_id,
            "symbol": symbol,
            "side": "sell",
            "type": "stop_limit",
            "base_size": base_size,
            "stop_price": stop_price,
            "limit_price": limit_price,
            "stop_triggered": False,
            "status": "open",
            "filled_size": 0.0,
            "average_filled_price": 0.0,
            "fee": 0.0,
        }
        self.open_orders[order_id] = order
        logger.info(
            "Paper stop-limit sell placed: %s %s stop=%.4f limit=%.4f (order_id=%s)",
            base_size,
            symbol,
            stop_price,
            limit_price,
            order_id,
        )
        return order_id

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order.

        Args:
            order_id: The order ID to cancel.

        Returns:
            True if the order was found and cancelled, False otherwise.
        """
        order_exists = order_id in self.open_orders
        if not order_exists:
            logger.warning("Cannot cancel order %s — not found in open_orders", order_id)
            return False
        self.open_orders[order_id]["status"] = "cancelled"
        del self.open_orders[order_id]
        return True

    def get_order(self, order_id: str) -> Dict:
        """Return order status dict for a given order ID.

        Checks open orders first, then filled orders.

        Args:
            order_id: The order ID to look up.

        Returns:
            Dict with status, filled_size, average_filled_price, fee.

        Raises:
            KeyError: If the order ID is not found.
        """
        order_in_open = order_id in self.open_orders
        if order_in_open:
            order = self.open_orders[order_id]
            return {
                "status": order["status"],
                "filled_size": order["filled_size"],
                "average_filled_price": order["average_filled_price"],
                "fee": order["fee"],
            }

        order_in_fills = order_id in self._trade_fills
        if order_in_fills:
            return self._trade_fills[order_id]

        raise KeyError(f"Order {order_id} not found")

    def process_tick(self, symbol: str, latest_price: float) -> List[str]:
        """Check all pending orders against the latest price and fill eligible ones.

        This should be called on every price tick from data_feed.

        Args:
            symbol: The trading pair that produced this tick.
            latest_price: The latest trade price.

        Returns:
            List of order IDs that were filled this tick.
        """
        self._current_prices[symbol] = latest_price
        filled_order_ids = []
        orders_to_process = list(self.open_orders.keys())

        for order_id in orders_to_process:
            order_exists = order_id in self.open_orders
            if not order_exists:
                continue

            order = self.open_orders[order_id]
            is_same_symbol = order["symbol"] == symbol
            if not is_same_symbol:
                continue

            order_type = order["type"]
            if order_type == "limit" and order["side"] == "buy":
                was_filled = self._try_fill_limit_buy(order_id, order, latest_price)
                if was_filled:
                    filled_order_ids.append(order_id)

            elif order_type == "limit" and order["side"] == "sell":
                was_filled = self._try_fill_limit_sell(order_id, order, latest_price)
                if was_filled:
                    filled_order_ids.append(order_id)

            elif order_type == "stop_limit":
                was_filled = self._try_fill_stop_limit(order_id, order, latest_price)
                if was_filled:
                    filled_order_ids.append(order_id)

        return filled_order_ids

    def _try_fill_limit_buy(
        self, order_id: str, order: Dict, latest_price: float
    ) -> bool:
        """Fill a limit buy if the price has crossed the limit.

        Args:
            order_id: ID of the order.
            order: Order dict.
            latest_price: Current market price.

        Returns:
            True if the order was filled.
        """
        price_at_or_below_limit = latest_price <= order["limit_price"]
        if not price_at_or_below_limit:
            return False

        fill_price = order["limit_price"]
        base_size = order["base_size"]
        cost = fill_price * base_size
        fee = cost * self.config.paper_maker_fee_pct
        total_cost = cost + fee

        base_currency = order["symbol"].split("-")[0]
        self.balance["USD"] = self.balance.get("USD", 0.0) - total_cost
        self.balance[base_currency] = self.balance.get(base_currency, 0.0) + base_size

        order["status"] = "filled"
        order["filled_size"] = base_size
        order["average_filled_price"] = fill_price
        order["fee"] = fee

        self._trade_fills[order_id] = {
            "status": "filled",
            "side": "buy",
            "filled_size": base_size,
            "average_filled_price": fill_price,
            "fee": fee,
        }
        del self.open_orders[order_id]
        return True

    def _try_fill_limit_sell(
        self, order_id: str, order: Dict, latest_price: float
    ) -> bool:
        """Fill a limit sell if the price has crossed the limit.

        Args:
            order_id: ID of the order.
            order: Order dict.
            latest_price: Current market price.

        Returns:
            True if the order was filled.
        """
        price_at_or_above_limit = latest_price >= order["limit_price"]
        if not price_at_or_above_limit:
            return False

        fill_price = order["limit_price"]
        base_size = order["base_size"]
        proceeds = fill_price * base_size
        fee = proceeds * self.config.paper_maker_fee_pct
        net_proceeds = proceeds - fee

        base_currency = order["symbol"].split("-")[0]
        self.balance["USD"] = self.balance.get("USD", 0.0) + net_proceeds
        current_base = self.balance.get(base_currency, 0.0)
        self.balance[base_currency] = current_base - base_size

        order["status"] = "filled"
        order["filled_size"] = base_size
        order["average_filled_price"] = fill_price
        order["fee"] = fee

        self._trade_fills[order_id] = {
            "status": "filled",
            "side": "sell",
            "filled_size": base_size,
            "average_filled_price": fill_price,
            "fee": fee,
        }
        del self.open_orders[order_id]
        return True

    def _try_fill_stop_limit(
        self, order_id: str, order: Dict, latest_price: float
    ) -> bool:
        """Trigger and fill a stop-limit sell when stop_price is breached.

        If the price gaps through limit_price, apply slippage.

        Args:
            order_id: ID of the order.
            order: Order dict.
            latest_price: Current market price.

        Returns:
            True if the order was filled this tick.
        """
        stop_not_triggered_yet = not order["stop_triggered"]
        if stop_not_triggered_yet:
            price_hit_stop = latest_price <= order["stop_price"]
            if not price_hit_stop:
                return False
            order["stop_triggered"] = True

        limit_price = order["limit_price"]
        gapped_through_limit = latest_price < limit_price
        if gapped_through_limit:
            slippage_price = limit_price * _SIMULATED_SLIPPAGE_FACTOR
            fill_price = min(slippage_price, latest_price)
        else:
            fill_price = limit_price

        base_size = order["base_size"]
        proceeds = fill_price * base_size
        fee = proceeds * self.config.paper_taker_fee_pct
        net_proceeds = proceeds - fee

        base_currency = order["symbol"].split("-")[0]
        self.balance["USD"] = self.balance.get("USD", 0.0) + net_proceeds
        current_base = self.balance.get(base_currency, 0.0)
        self.balance[base_currency] = current_base - base_size

        order["status"] = "filled"
        order["filled_size"] = base_size
        order["average_filled_price"] = fill_price
        order["fee"] = fee

        self._trade_fills[order_id] = {
            "status": "filled",
            "side": "sell",
            "filled_size": base_size,
            "average_filled_price": fill_price,
            "fee": fee,
        }
        del self.open_orders[order_id]
        return True

    async def _fill_check_loop(self) -> None:
        """Background REST polling loop — detects fills without WebSocket.

        Every 3 seconds: for each symbol that has at least one open order,
        fetches the current bid/ask mid-price via the ticker endpoint (not candles —
        candles can return empty for low-volume windows) and calls process_tick().

        Retries once after 1 second if the ticker fetch fails before logging a WARNING.
        Logs FILL_CHECK on every cycle and *** FILL *** on every order that fills.
        """
        try:
            while True:
                await asyncio.sleep(3.0)
                symbols_with_orders: Set[str] = set(
                    order["symbol"] for order in list(self.open_orders.values())
                )
                for symbol in symbols_with_orders:
                    price: Optional[float] = None
                    last_exc: Optional[Exception] = None
                    for attempt in range(2):
                        try:
                            price = self.get_ticker_price(symbol)
                            break
                        except Exception as exc:
                            last_exc = exc
                            if attempt == 0:
                                await asyncio.sleep(1.0)
                    if price is None:
                        logger.warning(
                            "FILL_CHECK symbol=%s — ticker fetch failed after retry: %s",
                            symbol,
                            last_exc,
                        )
                        continue

                    open_before = sum(
                        1 for o in self.open_orders.values() if o["symbol"] == symbol
                    )
                    filled_ids = self.process_tick(symbol, price)

                    logger.info(
                        "FILL_CHECK symbol=%s price=%.4f open_orders=%d filled=%d",
                        symbol,
                        price,
                        open_before,
                        len(filled_ids),
                    )
                    for fid in filled_ids:
                        fill = self._trade_fills.get(fid, {})
                        logger.info(
                            "*** FILL: %s %s size=%.8f @ %.4f order_id=%s ***",
                            symbol,
                            fill.get("side", "?"),
                            fill.get("filled_size", 0.0),
                            fill.get("average_filled_price", 0.0),
                            fid,
                        )
        except asyncio.CancelledError:
            logger.info("PaperExchange fill checker cancelled cleanly")
            raise

    def get_latest_price(self, symbol: str) -> float:
        """Return the most recently received price for a symbol.

        Returns the cached WebSocket tick price if available.  If no tick has
        arrived yet, fetches the latest 1-minute candle close via REST and caches
        it.  Raises RuntimeError if both sources fail — callers must not assume a
        fallback price exists.

        Args:
            symbol: Trading pair.

        Returns:
            Latest known price as float.

        Raises:
            RuntimeError: If neither the WebSocket cache nor REST can supply a price.
        """
        cached = self._current_prices.get(symbol)
        if cached is not None:
            return float(cached)

        try:
            candles = self._coinbase.get_recent_candles(symbol, granularity_seconds=60, limit=5)
            if len(candles) > 0:
                price = float(candles.iloc[-1]["close"])
                self._current_prices[symbol] = price
                logger.info(
                    "get_latest_price: %s — no WebSocket tick yet, fetched %.4f via REST",
                    symbol,
                    price,
                )
                return price
        except Exception as exc:
            logger.error("get_latest_price: REST fallback failed for %s: %s", symbol, exc)

        raise RuntimeError(
            f"No price available for {symbol} — WebSocket cache empty and REST fallback failed"
        )

    def market_buy(self, symbol: str, dollar_amount: float) -> tuple:
        """Execute a simulated market buy at the current price.

        Deducts dollar_amount * (1 + taker_fee) from the USD balance and
        credits base_currency with the resulting base size.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            dollar_amount: Amount in USD to spend.

        Returns:
            Tuple of (fill_price, base_bought, fee).
        """
        fill_price = self.get_latest_price(symbol)

        fee = dollar_amount * self.config.paper_taker_fee_pct
        total_cost = dollar_amount + fee
        base_bought = dollar_amount / fill_price

        base_currency = symbol.split("-")[0]
        self.balance["USD"] = self.balance.get("USD", 0.0) - total_cost
        self.balance[base_currency] = self.balance.get(base_currency, 0.0) + base_bought

        logger.info(
            "Paper market buy: %s amount=%.2f price=%.4f size=%.8f fee=%.4f",
            symbol,
            dollar_amount,
            fill_price,
            base_bought,
            fee,
        )
        return fill_price, base_bought, fee

    def _get_current_price(self, symbol: str) -> float:
        """Return price for synthetic orderbook generation (internal helper).

        Args:
            symbol: Trading pair.

        Returns:
            Current known price from WebSocket cache or REST fallback.
        """
        return self.get_latest_price(symbol)
