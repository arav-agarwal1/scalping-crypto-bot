"""Async WebSocket price and order book feed using the Coinbase Advanced Trade SDK."""

import asyncio
import logging
from collections import deque
from typing import Deque
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import pandas as pd
from coinbase.websocket import WSClient

from src.config import Config

logger = logging.getLogger(__name__)

_CANDLE_BUFFER_SIZE = 200  # candle count; for 5m bars this is 1000 min of history
_RECONNECT_BASE_SECONDS = 1.0
_RECONNECT_MAX_SECONDS = 30.0
_ORDERBOOK_DEPTH = 10


class DataFeed:
    """Maintains live price, candle, and order book state for multiple symbols.

    Connects to Coinbase WebSocket and keeps rolling in-memory state.
    On disconnect, reconnects with exponential backoff.
    """

    def __init__(self, config: Config) -> None:
        """Initialize the data feed.

        Args:
            config: Bot configuration with symbols and API keys.
        """
        self.config = config
        self._prices: Dict[str, float] = {}
        self._candles: Dict[str, Deque] = {}
        self._orderbooks: Dict[str, Dict] = {}
        self._ws_client: Optional[WSClient] = None
        self._running = False

        for symbol in self._all_symbols():
            self._prices[symbol] = 0.0
            self._candles[symbol] = deque(maxlen=_CANDLE_BUFFER_SIZE)
            self._orderbooks[symbol] = {"bids": {}, "asks": {}}

    def _all_symbols(self) -> List[str]:
        """Return the full list of symbols to subscribe to.

        In dca_grid mode, uses the grid symbol list so all 4 symbols receive
        WebSocket ticks.  Otherwise falls back to config.symbols.
        """
        if (
            self.config.strategy.mode == "dca_grid"
            and self.config.strategy.grid.enabled
            and self.config.strategy.grid.symbols
        ):
            return [s.symbol for s in self.config.strategy.grid.symbols]
        return list(self.config.symbols)

    def get_latest_price(self, symbol: str) -> float:
        """Return the most recent trade price for a symbol.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.

        Returns:
            Latest price as a float. Returns 0.0 if no tick received yet.
        """
        return float(self._prices.get(symbol, 0.0))

    def get_candles(self, symbol: str) -> pd.DataFrame:
        """Return the rolling candle buffer as a DataFrame.

        Args:
            symbol: Trading pair.

        Returns:
            DataFrame with columns: time, open, high, low, close, volume.
            Rows are sorted oldest to newest.
        """
        candle_list = list(self._candles.get(symbol, []))
        if len(candle_list) == 0:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(candle_list)
        df = df.sort_values("time").reset_index(drop=True)
        return df

    def get_orderbook(self, symbol: str) -> Dict:
        """Return the current order book state for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            Dict with 'bids' and 'asks' as lists of (price, size) tuples,
            sorted best-to-worst, limited to _ORDERBOOK_DEPTH levels.
        """
        raw_book = self._orderbooks.get(symbol, {"bids": {}, "asks": {}})

        raw_bids = raw_book.get("bids", {})
        sorted_bids = sorted(raw_bids.items(), key=lambda x: x[0], reverse=True)
        top_bids = [(price, size) for price, size in sorted_bids[:_ORDERBOOK_DEPTH] if size > 0.0]

        raw_asks = raw_book.get("asks", {})
        sorted_asks = sorted(raw_asks.items(), key=lambda x: x[0])
        top_asks = [(price, size) for price, size in sorted_asks[:_ORDERBOOK_DEPTH] if size > 0.0]

        return {"bids": top_bids, "asks": top_asks}

    async def start(self) -> None:
        """Start the WebSocket connection with automatic reconnect on failure."""
        self._running = True
        reconnect_delay = _RECONNECT_BASE_SECONDS
        while self._running:
            try:
                await self._connect_and_run()
                reconnect_delay = _RECONNECT_BASE_SECONDS
            except asyncio.CancelledError:
                logger.info("DataFeed cancelled — shutting down")
                break
            except Exception as exc:
                logger.warning(
                    "DataFeed disconnected: %s. Reconnecting in %.0fs",
                    exc,
                    reconnect_delay,
                )
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2.0, _RECONNECT_MAX_SECONDS)

    async def stop(self) -> None:
        """Signal the feed to stop reconnecting and close the connection."""
        self._running = False
        if self._ws_client is not None:
            try:
                self._ws_client.close()
            except Exception as exc:
                logger.warning("Error closing WebSocket: %s", exc)

    async def _connect_and_run(self) -> None:
        """Create a WebSocket client, subscribe, and process messages until error."""
        use_auth = bool(self.config.coinbase_api_key_name and self.config.coinbase_private_key)

        if use_auth:
            self._ws_client = WSClient(
                api_key=self.config.coinbase_api_key_name,
                api_secret=self.config.coinbase_private_key,
                on_message=self._handle_message,
                on_open=self._handle_open,
                on_close=self._handle_close,
            )
        else:
            self._ws_client = WSClient(
                on_message=self._handle_message,
                on_open=self._handle_open,
                on_close=self._handle_close,
            )

        symbols = self._all_symbols()
        logger.info("DataFeed connecting to Coinbase WebSocket for symbols: %s", symbols)
        self._ws_client.open()
        self._ws_client.subscribe(product_ids=symbols, channels=["ticker", "level2", "candles"])

        while self._running:
            await asyncio.sleep(0.1)

    def _handle_open(self) -> None:
        """Log successful WebSocket connection."""
        logger.info("DataFeed WebSocket connection opened")

    def _handle_close(self) -> None:
        """Log WebSocket disconnection."""
        logger.warning("DataFeed WebSocket connection closed")

    def _handle_message(self, msg: str) -> None:
        """Route an incoming WebSocket message to the appropriate handler.

        Args:
            msg: Raw message string from the WebSocket.
        """
        import json
        try:
            data = json.loads(msg)
        except Exception as exc:
            logger.warning("Failed to parse WebSocket message: %s", exc)
            return

        channel = data.get("channel", "")
        events = data.get("events", [])

        if channel == "ticker":
            self._handle_ticker_events(events)
        elif channel == "l2_data":
            self._handle_level2_events(events)
        elif channel == "candles":
            self._handle_candle_events(events)

    def _handle_ticker_events(self, events: List[Dict]) -> None:
        """Update the latest price from ticker channel events.

        Args:
            events: List of ticker event dicts.
        """
        for event in events:
            tickers = event.get("tickers", [])
            for ticker in tickers:
                symbol = ticker.get("product_id", "")
                price_str = ticker.get("price", "0")
                if symbol and price_str:
                    price = float(price_str)
                    self._prices[symbol] = price
                    logger.info("WS_TICK: %s price=%.4f", symbol, price)

    def _handle_level2_events(self, events: List[Dict]) -> None:
        """Update order book state from level2 channel events.

        Snapshot events replace the book. Update events modify individual levels.

        Args:
            events: List of level2 event dicts.
        """
        for event in events:
            event_type = event.get("type", "")
            symbol = event.get("product_id", "")
            if not symbol:
                continue

            if symbol not in self._orderbooks:
                self._orderbooks[symbol] = {"bids": {}, "asks": {}}

            updates = event.get("updates", [])
            if event_type == "snapshot":
                self._orderbooks[symbol] = {"bids": {}, "asks": {}}

            for update in updates:
                side = update.get("side", "")
                price = float(update.get("price_level", 0.0))
                size = float(update.get("new_quantity", 0.0))
                if side == "bid":
                    self._orderbooks[symbol]["bids"][price] = size
                elif side == "offer":
                    self._orderbooks[symbol]["asks"][price] = size

    def _handle_candle_events(self, events: List[Dict]) -> None:
        """Update the rolling candle buffer from candles channel events.

        Args:
            events: List of candle event dicts.
        """
        for event in events:
            candles = event.get("candles", [])
            for candle in candles:
                symbol = candle.get("product_id", "")
                if not symbol:
                    continue

                if symbol not in self._candles:
                    self._candles[symbol] = deque(maxlen=_CANDLE_BUFFER_SIZE)

                candle_row = {
                    "time": int(candle.get("start", 0)),
                    "open": float(candle.get("open", 0.0)),
                    "high": float(candle.get("high", 0.0)),
                    "low": float(candle.get("low", 0.0)),
                    "close": float(candle.get("close", 0.0)),
                    "volume": float(candle.get("volume", 0.0)),
                }
                self._candles[symbol].append(candle_row)

    def seed_candles_from_rest(self, symbol: str, candle_df: pd.DataFrame) -> None:
        """Populate the candle buffer from a REST API response before WebSocket connects.

        Args:
            symbol: Trading pair.
            candle_df: DataFrame from CoinbaseExchange.get_recent_candles.
        """
        if symbol not in self._candles:
            self._candles[symbol] = deque(maxlen=_CANDLE_BUFFER_SIZE)

        for _, row in candle_df.iterrows():
            candle_row = {
                "time": int(row["time"]),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            self._candles[symbol].append(candle_row)

        logger.info("Seeded %d candles for %s from REST API", len(candle_df), symbol)
