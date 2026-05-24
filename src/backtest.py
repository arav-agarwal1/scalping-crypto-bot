"""Historical candle replay engine. Uses the same signal/risk logic as live trading."""

import logging
from collections import deque
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.config import Config
from src.indicators import ema
from src.indicators import orderbook_imbalance
from src.indicators import rsi
from src.indicators import volume_zscore
from src.ledger import Ledger
from src.metrics import summary as compute_summary
from src.risk import RiskManager
from src.signals import should_enter_long

logger = logging.getLogger(__name__)

_CANDLE_BUFFER_SIZE = 200
_BACKTEST_SYMBOL_DEFAULT = "BTC-USD"


class MockDataFeed:
    """Deterministic candle stream for backtest replay.

    Unlike the live DataFeed, this does not use WebSocket. It is fed
    candles one at a time by BacktestEngine.
    """

    def __init__(self) -> None:
        """Initialize an empty mock data feed."""
        self._candle_buffer: Dict[str, deque] = {}
        self._prices: Dict[str, float] = {}
        self._orderbooks: Dict[str, Dict] = {}

    def push_candle(self, symbol: str, candle_row: Dict) -> None:
        """Add a new candle to the buffer for a symbol.

        Args:
            symbol: Trading pair.
            candle_row: Dict with keys: time, open, high, low, close, volume.
        """
        if symbol not in self._candle_buffer:
            self._candle_buffer[symbol] = deque(maxlen=_CANDLE_BUFFER_SIZE)
        self._candle_buffer[symbol].append(candle_row)
        self._prices[symbol] = float(candle_row["close"])
        self._orderbooks[symbol] = _synthetic_orderbook(float(candle_row["close"]))

    def get_candles(self, symbol: str) -> pd.DataFrame:
        """Return the current candle buffer as a DataFrame.

        Args:
            symbol: Trading pair.

        Returns:
            DataFrame sorted oldest to newest.
        """
        buffer = self._candle_buffer.get(symbol, deque())
        candle_list = list(buffer)
        if len(candle_list) == 0:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(candle_list)
        df = df.sort_values("time").reset_index(drop=True)
        return df

    def get_latest_price(self, symbol: str) -> float:
        """Return the most recent close price for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            Latest close price as float.
        """
        return float(self._prices.get(symbol, 0.0))

    def get_orderbook(self, symbol: str) -> Dict:
        """Return a synthetic order book based on the latest price.

        Args:
            symbol: Trading pair.

        Returns:
            Dict with 'bids' and 'asks' lists of (price, size) tuples.
        """
        return self._orderbooks.get(symbol, {"bids": [], "asks": []})


class MockNewsFeed:
    """Neutral news feed stub for backtesting.

    Backtest does not use live news. All sentiment is neutral and no high-impact
    events are flagged. See README for limitations of this approach.
    """

    def get_sentiment_score(self, symbol: str, lookback_minutes: int = 15) -> float:
        """Return neutral sentiment for backtest.

        Args:
            symbol: Trading pair (unused).
            lookback_minutes: Lookback window (unused).

        Returns:
            0.0 (neutral).
        """
        return 0.0

    def has_high_impact_news(self, symbol: str, lookback_minutes: int = 5) -> bool:
        """Return False — no high-impact news in backtest.

        Args:
            symbol: Trading pair (unused).
            lookback_minutes: Lookback window (unused).

        Returns:
            False.
        """
        return False

    def is_trending(self, symbol: str) -> bool:
        """Return False — no trending data in backtest.

        Args:
            symbol: Trading pair (unused).

        Returns:
            False.
        """
        return False

    def is_healthy(self) -> bool:
        """Return True — the mock feed is always considered healthy.

        Returns:
            True.
        """
        return True


class BacktestEngine:
    """Replays historical candles through signal/risk/execution logic."""

    def __init__(self, config: Config, ledger: Ledger) -> None:
        """Initialize the backtest engine.

        Args:
            config: Bot configuration.
            ledger: Ledger for recording simulated trades.
        """
        self.config = config
        self.ledger = ledger
        self.console = Console()

    def run(self, symbol: str, candles_df: pd.DataFrame) -> None:
        """Replay a candle DataFrame and simulate trading.

        Uses the next bar's open as the entry price to avoid lookahead bias.
        For each bar, checks TP and SL against the bar's high and low.
        SL wins if both TP and SL are breached on the same bar (pessimistic fill).

        Args:
            symbol: Trading pair.
            candles_df: DataFrame with columns: time, open, high, low, close, volume.
        """
        candles_df = candles_df.sort_values("time").reset_index(drop=True)
        self.console.print(f"\n[bold blue]Backtest: {symbol}[/bold blue]")
        self.console.print(f"Candles: {len(candles_df)}, from {candles_df['time'].iloc[0]} to {candles_df['time'].iloc[-1]}\n")

        mock_data_feed = MockDataFeed()
        mock_news_feed = MockNewsFeed()
        risk_manager = RiskManager(self.config, starting_equity=self.config.paper_starting_equity)

        simulated_equity = self.config.paper_starting_equity
        open_position: Optional[Dict] = None
        trade_count = 0
        current_day: Optional[str] = None

        for bar_index in range(len(candles_df)):
            candle = candles_df.iloc[bar_index]
            candle_row = {
                "time": int(candle["time"]),
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"]),
                "volume": float(candle["volume"]),
            }
            mock_data_feed.push_candle(symbol, candle_row)

            candle_day = datetime.fromtimestamp(
                int(candle["time"]), tz=timezone.utc
            ).date().isoformat()
            is_new_day = current_day is not None and candle_day != current_day
            if is_new_day:
                risk_manager.reset_for_new_day(simulated_equity)
            current_day = candle_day

            is_last_bar = bar_index == len(candles_df) - 1

            if open_position is not None:
                trade_closed = _check_position_exit(
                    open_position=open_position,
                    candle=candle_row,
                    ledger=self.ledger,
                    risk_manager=risk_manager,
                    taker_fee_pct=self.config.paper_taker_fee_pct,
                    maker_fee_pct=self.config.paper_maker_fee_pct,
                )
                if trade_closed:
                    closed_trade = trade_closed
                    simulated_equity = simulated_equity + closed_trade["pnl"]
                    open_position = None
                    trade_count = trade_count + 1

            if open_position is None and not is_last_bar:
                can_open, reason = risk_manager.can_open_position(simulated_equity)
                if not can_open:
                    logger.debug("Circuit breaker: %s", reason)
                    continue

                signal, reasons = should_enter_long(symbol, mock_data_feed, mock_news_feed, self.config)
                if not signal:
                    continue

                next_candle = candles_df.iloc[bar_index + 1]
                entry_price = float(next_candle["open"])
                stop_price = entry_price * (1.0 - self.config.stop_loss_pct)
                tp_price = entry_price * (1.0 + self.config.take_profit_pct)
                sl_limit_price = stop_price * 0.998

                size = risk_manager.calculate_position_size(
                    simulated_equity, entry_price, stop_price
                )
                if size <= 0.0:
                    continue

                # Cap position so notional does not exceed account equity (no leverage)
                max_affordable_size = simulated_equity / entry_price
                if size > max_affordable_size:
                    size = max_affordable_size

                entry_time = datetime.fromtimestamp(
                    int(candles_df.iloc[bar_index + 1]["time"]), tz=timezone.utc
                )
                entry_fee = entry_price * size * self.config.paper_taker_fee_pct

                trade_id = self.ledger.insert_trade_open(
                    symbol=symbol,
                    mode="backtest",
                    entry_time=entry_time,
                    entry_price=entry_price,
                    entry_order_id=f"BT-{bar_index}",
                    size=size,
                    tp_price=tp_price,
                    sl_price=stop_price,
                    signal_reasons=reasons,
                )
                risk_manager.record_trade_open()

                open_position = {
                    "trade_id": trade_id,
                    "symbol": symbol,
                    "entry_price": entry_price,
                    "size": size,
                    "tp_price": tp_price,
                    "stop_price": stop_price,
                    "sl_limit_price": sl_limit_price,
                    "entry_fee": entry_fee,
                }

        backtest_trades = self.ledger.get_all_trades(mode="backtest")
        metrics = compute_summary(backtest_trades)
        _print_metrics_table(self.console, metrics, symbol)

    def load_historical_candles(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        """Fetch historical candles from Coinbase REST API.

        Args:
            symbol: Trading pair.
            lookback_days: Number of days to look back.

        Returns:
            DataFrame with OHLCV candles sorted oldest to newest.
        """
        import time
        from coinbase.rest import RESTClient

        client = RESTClient(
            api_key=self.config.coinbase_api_key_name,
            api_secret=self.config.coinbase_private_key,
        )

        granularity_seconds = self.config.candle_granularity_seconds
        _GRANULARITY_MAP = {
            60: "ONE_MINUTE",
            300: "FIVE_MINUTE",
            900: "FIFTEEN_MINUTE",
            3600: "ONE_HOUR",
            21600: "SIX_HOUR",
            86400: "ONE_DAY",
        }
        granularity_str = _GRANULARITY_MAP.get(granularity_seconds, "ONE_MINUTE")

        end_time = int(time.time())
        start_time = end_time - lookback_days * 86400

        all_rows = []
        batch_size = 300
        batch_start = start_time

        while batch_start < end_time:
            batch_end = min(batch_start + batch_size * granularity_seconds, end_time)
            try:
                response = client.get_candles(
                    product_id=symbol,
                    start=str(batch_start),
                    end=str(batch_end),
                    granularity=granularity_str,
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
                logger.error("Error fetching candles for %s: %s", symbol, exc)

            batch_start = batch_end

        df = pd.DataFrame(all_rows)
        if len(df) > 0:
            df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
        return df


def _check_position_exit(
    open_position: Dict,
    candle: Dict,
    ledger: Ledger,
    risk_manager: RiskManager,
    taker_fee_pct: float = 0.006,
    maker_fee_pct: float = 0.004,
) -> Optional[Dict]:
    """Check if TP or SL was hit on this bar and close the position if so.

    Pessimistic fill: if both TP and SL are within the bar's range,
    SL is assumed to have filled (worst case).

    Args:
        open_position: Current open position dict.
        candle: The current bar's OHLCV dict.
        ledger: Ledger for updating the trade record.
        risk_manager: RiskManager for recording the close.
        taker_fee_pct: Taker fee rate (used for SL exits).
        maker_fee_pct: Maker fee rate (used for TP limit exits).

    Returns:
        Dict with pnl if the position was closed, None otherwise.
    """
    bar_high = candle["high"]
    bar_low = candle["low"]
    tp_price = open_position["tp_price"]
    stop_price = open_position["stop_price"]
    sl_limit_price = open_position["sl_limit_price"]
    entry_price = open_position["entry_price"]
    size = open_position["size"]
    entry_fee = open_position["entry_fee"]
    trade_id = open_position["trade_id"]

    tp_hit = bar_high >= tp_price
    sl_hit = bar_low <= stop_price

    if not tp_hit and not sl_hit:
        return None

    if sl_hit:
        fill_price_raw = sl_limit_price
        gap_through_limit = bar_low < sl_limit_price
        if gap_through_limit:
            slippage_price = sl_limit_price * 0.998
            fill_price = min(slippage_price, bar_low)
        else:
            fill_price = fill_price_raw
        exit_reason = "sl"
        exit_fee_rate = taker_fee_pct
    else:
        fill_price = tp_price
        exit_reason = "tp"
        exit_fee_rate = maker_fee_pct

    exit_fee = fill_price * size * exit_fee_rate
    total_fees = entry_fee + exit_fee
    gross_pnl = (fill_price - entry_price) * size
    net_pnl = gross_pnl - total_fees

    exit_time = datetime.fromtimestamp(candle["time"], tz=timezone.utc)
    ledger.update_trade_close(
        trade_id=trade_id,
        exit_time=exit_time,
        exit_price=fill_price,
        exit_reason=exit_reason,
        fees_paid=total_fees,
        pnl=net_pnl,
    )
    risk_manager.record_trade_close(pnl=net_pnl)
    logger.info(
        "Backtest trade closed: exit_reason=%s exit_price=%.4f pnl=%.4f",
        exit_reason,
        fill_price,
        net_pnl,
    )
    return {"pnl": net_pnl}


def _synthetic_orderbook(price: float) -> Dict:
    """Build a synthetic balanced orderbook around a price for backtest.

    Args:
        price: Latest close price.

    Returns:
        Dict with 'bids' and 'asks' lists that produce imbalance > 0.55.
    """
    bids = []
    asks = []
    for i in range(10):
        bid_price = price * (1.0 - (i + 1) * 0.0001)
        ask_price = price * (1.0 + (i + 1) * 0.0001)
        bid_size = 1.5
        ask_size = 1.0
        bids.append((bid_price, bid_size))
        asks.append((ask_price, ask_size))
    return {"bids": bids, "asks": asks}


def _print_metrics_table(console: Console, metrics: Dict, symbol: str) -> None:
    """Print a formatted metrics table to the terminal.

    Args:
        console: Rich console instance.
        metrics: Dict from metrics.summary().
        symbol: Trading pair for the title.
    """
    table = Table(title=f"Backtest Results — {symbol}", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim", width=30)
    table.add_column("Value", justify="right")

    trade_count = metrics.get("trade_count", 0)
    total_ret = metrics.get("total_return", 0.0)
    wr = metrics.get("win_rate", 0.0)
    pf = metrics.get("profit_factor", 0.0)
    sharpe = metrics.get("sharpe_ratio", 0.0)
    dd = metrics.get("max_drawdown", 0.0)
    avg_dur = metrics.get("avg_duration_minutes", 0.0)

    table.add_row("Trades", str(trade_count))
    table.add_row("Total Return", f"{total_ret:+.4f}")
    table.add_row("Win Rate", f"{wr * 100:.1f}%")
    table.add_row("Profit Factor", f"{pf:.2f}")
    table.add_row("Sharpe Ratio", f"{sharpe:.3f}")
    table.add_row("Max Drawdown", f"{dd * 100:.2f}%")
    table.add_row("Avg Trade Duration", f"{avg_dur:.1f} min")

    console.print(table)
