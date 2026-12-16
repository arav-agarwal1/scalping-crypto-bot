"""Coinbase Advanced Trade exchange wrapper for live order management."""

import logging
import time
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import pandas as pd
from coinbase.rest import RESTClient

from src.config import Config

logger = logging.getLogger(__name__)

_RETRY_DELAY_SECONDS = 1.0


class CoinbaseExchange:
    """Wraps the Coinbase Advanced Trade REST SDK for live trading.

    All methods retry once on transient network errors and raise immediately
    on authentication or authorization errors.
    """

    def __init__(self, config: Config) -> None:
        """Initialize the Coinbase REST client.

        Args:
            config: Bot configuration with api_key_name and private_key.
        """
        self.config = config
        self._client = RESTClient(
            api_key=config.coinbase_api_key_name,
            api_secret=config.coinbase_private_key,
        )

    def get_balance(self, currency: str) -> float:
        """Return the available balance for the given currency.

        Args:
            currency: Currency code, e.g. 'USD' or 'BTC'.

        Returns:
            Available balance as a float.

        Raises:
            Exception: On authentication errors or unrecoverable API failures.
        """
        response = self._call_with_retry(lambda: self._client.get_accounts())
        accounts = response.accounts
        for account in accounts:
            if account.currency == currency:
                available = account.available_balance.value
                return float(available)
        return 0.0

    def get_total_balances(self) -> Dict[str, float]:
        """Return {currency: available + hold} for every account in one call.

        Returns:
            Dict keyed by currency code.
        """
        response = self._call_with_retry(lambda: self._client.get_accounts())
        balances: Dict[str, float] = {}
        for account in response.accounts:
            available = float(account.available_balance.value)
            hold_value = 0.0
            hold = getattr(account, "hold", None)
            if hold is not None:
                hold_value = float(hold.value)
            previous = balances.get(account.currency, 0.0)
            balances[account.currency] = previous + available + hold_value
        return balances

    def get_latest_price(self, symbol: str) -> float:
        """Return the current price for a symbol (bid/ask mid via the ticker).

        The grid strategy and heartbeat call get_latest_price on whichever
        exchange they are given, so the live wrapper must provide it.

        Args:
            symbol: Trading pair.

        Returns:
            Mid-price as float.
        """
        return self.get_ticker_price(symbol)

    def get_orderbook(self, symbol: str, depth: int = 10) -> Dict:
        """Return the top N levels of the order book for a symbol.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            depth: Number of price levels per side to return.

        Returns:
            Dict with 'bids' and 'asks' as lists of (price, size) tuples.
        """
        response = self._call_with_retry(
            lambda: self._client.get_best_bid_ask(product_ids=[symbol])
        )
        bids = []
        asks = []
        pricebooks = response.pricebooks
        for book in pricebooks:
            for bid_entry in book.bids[:depth]:
                bids.append((float(bid_entry.price), float(bid_entry.size)))
            for ask_entry in book.asks[:depth]:
                asks.append((float(ask_entry.price), float(ask_entry.size)))
        return {"bids": bids, "asks": asks}

    def get_ticker_price(self, symbol: str) -> float:
        """Return the current mid-market price for a symbol via the bid/ask endpoint.

        Faster and more reliable than candles — there are always resting orders even
        when no trades have occurred in the last candle window.

        Args:
            symbol: Trading pair, e.g. 'AVAX-USD'.

        Returns:
            Mid-price as (best_bid + best_ask) / 2.  Falls back to whichever side
            is available if the book is one-sided.

        Raises:
            RuntimeError: If the API returns no price levels at all.
        """
        response = self._call_with_retry(
            lambda: self._client.get_best_bid_ask(product_ids=[symbol])
        )
        for book in response.pricebooks:
            best_bid = float(book.bids[0].price) if book.bids else None
            best_ask = float(book.asks[0].price) if book.asks else None
            if best_bid is not None and best_ask is not None:
                return (best_bid + best_ask) / 2.0
            if best_bid is not None:
                return best_bid
            if best_ask is not None:
                return best_ask
        raise RuntimeError(f"get_ticker_price: no bid/ask data returned for {symbol}")

    def get_recent_candles(
        self, symbol: str, granularity_seconds: int, limit: int
    ) -> pd.DataFrame:
        """Return recent OHLCV candles as a DataFrame.

        Args:
            symbol: Trading pair.
            granularity_seconds: Candle interval in seconds (e.g. 60 for 1m).
            limit: Number of candles to return.

        Returns:
            DataFrame with columns: time, open, high, low, close, volume.
        """
        granularity_map = {
            60: "ONE_MINUTE",
            300: "FIVE_MINUTE",
            900: "FIFTEEN_MINUTE",
            3600: "ONE_HOUR",
            21600: "SIX_HOUR",
            86400: "ONE_DAY",
        }
        granularity_str = granularity_map.get(granularity_seconds, "ONE_MINUTE")

        end_time = int(time.time())
        start_time = end_time - granularity_seconds * limit

        response = self._call_with_retry(
            lambda: self._client.get_candles(
                product_id=symbol,
                start=str(start_time),
                end=str(end_time),
                granularity=granularity_str,
            )
        )

        rows = []
        for candle in response.candles:
            row = {
                "time": int(candle.start),
                "open": float(candle.open),
                "high": float(candle.high),
                "low": float(candle.low),
                "close": float(candle.close),
                "volume": float(candle.volume),
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        if len(df) > 0:
            df = df.sort_values("time").reset_index(drop=True)
        return df

    def get_daily_candles(self, symbol: str, days: int) -> pd.DataFrame:
        """Fetch the last `days` daily OHLCV candles from Coinbase.

        Paginates automatically if days > 300 (the API's per-request maximum).

        Args:
            symbol: Trading pair, e.g. 'SOL-USD'.
            days: Number of calendar days to look back from now.

        Returns:
            DataFrame with columns: time, open, high, low, close, volume,
            sorted oldest to newest.
        """
        end_time = int(time.time())
        start_time = end_time - days * 86400

        all_rows = []
        _BATCH_DAYS = 300
        batch_start = start_time

        while batch_start < end_time:
            batch_end = min(batch_start + _BATCH_DAYS * 86400, end_time)
            try:
                response = self._call_with_retry(
                    lambda: self._client.get_candles(
                        product_id=symbol,
                        start=str(batch_start),
                        end=str(batch_end),
                        granularity="ONE_DAY",
                    )
                )
                for candle in response.candles:
                    all_rows.append({
                        "time": int(candle.start),
                        "open": float(candle.open),
                        "high": float(candle.high),
                        "low": float(candle.low),
                        "close": float(candle.close),
                        "volume": float(candle.volume),
                    })
            except Exception as exc:
                logger.error("Error fetching daily candles for %s: %s", symbol, exc)

            batch_start = batch_end

        df = pd.DataFrame(all_rows)
        if len(df) > 0:
            df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
        return df

    def place_limit_buy(self, symbol: str, base_size: float, limit_price: float) -> str:
        """Place a GTC limit buy order.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            base_size: Quantity to buy in base currency.
            limit_price: Maximum price to pay per unit.

        Returns:
            Order ID string from Coinbase.
        """
        import uuid as uuid_module
        client_order_id = str(uuid_module.uuid4())
        response = self._call_with_retry(
            lambda: self._client.limit_order_gtc_buy(
                client_order_id=client_order_id,
                product_id=symbol,
                base_size=str(base_size),
                limit_price=str(limit_price),
            )
        )
        order_id = response.success_response.order_id
        logger.info(
            "Limit buy placed: %s %s @ %.4f → order_id=%s",
            base_size,
            symbol,
            limit_price,
            order_id,
        )
        return order_id

    def place_limit_sell(self, symbol: str, base_size: float, limit_price: float) -> str:
        """Place a GTC limit sell order.

        Args:
            symbol: Trading pair.
            base_size: Quantity to sell in base currency.
            limit_price: Minimum price to accept per unit.

        Returns:
            Order ID string from Coinbase.
        """
        import uuid as uuid_module
        client_order_id = str(uuid_module.uuid4())
        response = self._call_with_retry(
            lambda: self._client.limit_order_gtc_sell(
                client_order_id=client_order_id,
                product_id=symbol,
                base_size=str(base_size),
                limit_price=str(limit_price),
            )
        )
        order_id = response.success_response.order_id
        logger.info(
            "Limit sell placed: %s %s @ %.4f → order_id=%s",
            base_size,
            symbol,
            limit_price,
            order_id,
        )
        return order_id

    def place_stop_limit_sell(
        self, symbol: str, base_size: float, stop_price: float, limit_price: float
    ) -> str:
        """Place a stop-limit sell order.

        Args:
            symbol: Trading pair.
            base_size: Quantity to sell.
            stop_price: Price at which the stop triggers.
            limit_price: Limit price after stop is triggered.

        Returns:
            Order ID string from Coinbase.
        """
        import uuid as uuid_module
        client_order_id = str(uuid_module.uuid4())
        response = self._call_with_retry(
            lambda: self._client.stop_limit_order_gtc_sell(
                client_order_id=client_order_id,
                product_id=symbol,
                base_size=str(base_size),
                limit_price=str(limit_price),
                stop_price=str(stop_price),
            )
        )
        order_id = response.success_response.order_id
        logger.info(
            "Stop-limit sell placed: %s %s stop=%.4f limit=%.4f → order_id=%s",
            base_size,
            symbol,
            stop_price,
            limit_price,
            order_id,
        )
        return order_id

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order.

        Args:
            order_id: The Coinbase order ID to cancel.

        Returns:
            True if cancellation was acknowledged.
        """
        response = self._call_with_retry(
            lambda: self._client.cancel_orders(order_ids=[order_id])
        )
        results = response.results
        for result in results:
            if result.order_id == order_id:
                return result.success
        return False

    def get_order(self, order_id: str) -> Dict:
        """Fetch the current status of an order.

        Args:
            order_id: The Coinbase order ID.

        Returns:
            Dict with keys: status, filled_size, average_filled_price, fee.
        """
        response = self._call_with_retry(
            lambda: self._client.get_order(order_id=order_id)
        )
        order = response.order
        # Coinbase reports upper-case statuses ("FILLED"); callers compare
        # against the lower-case values PaperExchange uses.
        status = str(order.status).lower()
        filled_size = float(order.filled_size) if order.filled_size else 0.0
        avg_price = float(order.average_filled_price) if order.average_filled_price else 0.0
        fee = float(order.total_fees) if order.total_fees else 0.0
        return {
            "status": status,
            "filled_size": filled_size,
            "average_filled_price": avg_price,
            "fee": fee,
        }

    def _call_with_retry(self, fn):
        """Call an SDK function, retrying once on transient errors.

        Args:
            fn: Zero-argument callable wrapping an SDK method.

        Returns:
            The SDK response on success.

        Raises:
            Exception: On auth errors or failure after one retry.
        """
        try:
            return fn()
        except Exception as first_error:
            error_message = str(first_error).lower()
            is_auth_error = "401" in error_message or "403" in error_message or "unauthorized" in error_message
            if is_auth_error:
                logger.error("Authentication error — not retrying: %s", first_error)
                raise

            logger.warning("Transient error, retrying once: %s", first_error)
            time.sleep(_RETRY_DELAY_SECONDS)
            return fn()
