"""Historical candle replay engine supporting both DCA+Grid and legacy scalping.

Sentiment is simulated as neutral (0.0) throughout all backtests — the news
feed cannot be replayed from historical data.  This means the backtest validates
the mechanical price-based logic (grid fills, DCA timing) but cannot validate
the sentiment circuit breakers.  See README for this limitation.
"""

import logging
import math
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
from src.metrics import dca_summary
from src.metrics import grid_cycle_count
from src.metrics import max_drawdown
from src.metrics import summary as compute_summary
from src.range_calibrator import compute_grid_range_from_candles
from src.risk import RiskManager
from src.legacy.scalping_signals import should_enter_long

logger = logging.getLogger(__name__)

_CANDLE_BUFFER_SIZE = 200
_BACKTEST_SYMBOL_DEFAULT = "BTC-USD"


# ---------------------------------------------------------------------------
# Mock feed helpers (shared between scalping and DCA/Grid backtests)
# ---------------------------------------------------------------------------


class MockDataFeed:
    """Deterministic candle stream for backtest replay."""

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
            Latest close price.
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

    All sentiment is 0.0 (neutral) and no high-impact news is flagged.
    The sentiment circuit breakers in DCA/Grid are therefore bypassed in
    the backtest — this is documented behaviour, not a bug.
    """

    def get_sentiment_score(self, symbol: str, lookback_minutes: int = 15) -> float:
        """Return 0.0 — neutral sentiment for all backtest candles.

        Args:
            symbol: Unused.
            lookback_minutes: Unused.

        Returns:
            0.0.
        """
        return 0.0

    def has_high_impact_news(self, symbol: str, lookback_minutes: int = 5) -> bool:
        """Return False — no high-impact news in backtest.

        Args:
            symbol: Unused.
            lookback_minutes: Unused.

        Returns:
            False.
        """
        return False

    def is_trending(self, symbol: str) -> bool:
        """Return False — no trending data in backtest.

        Args:
            symbol: Unused.

        Returns:
            False.
        """
        return False

    def is_healthy(self) -> bool:
        """Return True — the mock feed is always healthy.

        Returns:
            True.
        """
        return True


# ---------------------------------------------------------------------------
# Main backtest engine
# ---------------------------------------------------------------------------


class BacktestEngine:
    """Replays historical candles through DCA+Grid and optional scalping logic."""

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
        """Replay a candle DataFrame using the legacy scalping strategy.

        Legacy entry point retained for backward compat.  The DCA+Grid
        backtest is run via run_dca_grid_backtest().

        Args:
            symbol: Trading pair.
            candles_df: OHLCV candle DataFrame.
        """
        candles_df = candles_df.sort_values("time").reset_index(drop=True)
        self.console.print(f"\n[bold blue]Scalping Backtest: {symbol}[/bold blue]")
        self.console.print(
            f"Candles: {len(candles_df)}, "
            f"from {candles_df['time'].iloc[0]} to {candles_df['time'].iloc[-1]}\n"
        )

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
                    simulated_equity = simulated_equity + trade_closed["pnl"]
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

                size = risk_manager.calculate_position_size(simulated_equity, entry_price, stop_price)
                if size <= 0.0:
                    continue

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
                    strategy="scalping",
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
        scalping_trades = [t for t in backtest_trades if t.get("strategy") == "scalping"]
        metrics = compute_summary(scalping_trades)
        _print_scalping_metrics_table(self.console, metrics, symbol)

    def run_dca_grid_backtest(
        self,
        btc_candles: pd.DataFrame,
        grid_candles: pd.DataFrame,
    ) -> None:
        """Simulate the full DCA+Grid strategy on historical candles.

        When DCA is disabled only the grid simulation runs and only the grid
        and combined tables are printed (no DCA table).
        Sentiment is neutral throughout — circuit breakers are not exercised.

        Args:
            btc_candles: OHLCV DataFrame for the DCA symbol (ignored when DCA disabled).
            grid_candles: OHLCV DataFrame for the Grid symbol.
        """
        self.console.print("\n[bold blue]DCA + Grid Backtest[/bold blue]")

        dca_cfg = self.config.strategy.dca
        grid_cfg = self.config.strategy.grid
        starting_equity = self.config.paper_starting_equity

        dca_enabled = dca_cfg.enabled
        dca_allocation = starting_equity * dca_cfg.allocation_pct if dca_enabled else 0.0
        # TODO: multi-symbol grid backtest — uses only the first symbol's allocation
        first_sym = grid_cfg.symbols[0] if grid_cfg.symbols else None
        grid_allocation = starting_equity * first_sym.allocation_pct if first_sym else 0.0

        dca_result: Optional[Dict] = None
        if dca_enabled:
            dca_result = _simulate_dca(
                config=self.config,
                candles_df=btc_candles,
                allocation=dca_allocation,
                ledger=self.ledger,
                fee_pct=self.config.paper_taker_fee_pct,
            )

        grid_result = _simulate_grid(
            config=self.config,
            candles_df=grid_candles,
            allocation=grid_allocation,
            ledger=self.ledger,
            fee_pct=self.config.paper_taker_fee_pct,
        )

        _print_dca_grid_results(
            console=self.console,
            dca_result=dca_result,
            grid_result=grid_result,
            starting_equity=starting_equity,
            dca_allocation=dca_allocation,
            grid_allocation=grid_allocation,
        )

    def load_historical_candles(
        self,
        symbol: str,
        lookback_days: int,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch historical candles from Coinbase REST API.

        Args:
            symbol: Trading pair.
            lookback_days: Number of days to look back from end_date.
            end_date: End of the window (timezone-aware). Defaults to now if None.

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

        if end_date is not None:
            end_time = int(end_date.timestamp())
        else:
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


# ---------------------------------------------------------------------------
# DCA simulation
# ---------------------------------------------------------------------------


def _simulate_dca(
    config: Config,
    candles_df: pd.DataFrame,
    allocation: float,
    ledger: Ledger,
    fee_pct: float,
) -> Dict:
    """Replay DCA buys on a candle DataFrame.

    Buys dca_dollar_amount of the ticker every interval_hours.  Uses the
    candle close as the fill price.  Records each buy to the ledger with
    strategy='dca'.

    Args:
        config: Bot configuration.
        candles_df: OHLCV candles for the DCA symbol.
        allocation: Total USD allocated to DCA sub-strategy.
        ledger: Ledger for recording trades.
        fee_pct: Taker fee fraction applied to each purchase.

    Returns:
        Dict with DCA summary metrics.
    """
    if len(candles_df) == 0:
        return _empty_dca_result()

    candles_df = candles_df.sort_values("time").reset_index(drop=True)
    dca_cfg = config.strategy.dca
    symbol = dca_cfg.symbol
    dollar_amount = dca_cfg.dollar_amount
    granularity_seconds = config.candle_granularity_seconds
    candles_per_interval = max(1, int(dca_cfg.interval_hours * 3600 / granularity_seconds))

    total_invested = 0.0
    total_base_bought = 0.0
    buy_count = 0
    equity_curve: List[float] = []
    remaining_cash = allocation

    for bar_index in range(len(candles_df)):
        is_buy_bar = (bar_index % candles_per_interval) == 0
        if not is_buy_bar:
            continue

        funds_available = remaining_cash >= dollar_amount
        if not funds_available:
            break

        candle = candles_df.iloc[bar_index]
        fill_price = float(candle["close"])
        if fill_price <= 0.0:
            continue

        fee = dollar_amount * fee_pct
        total_cost = dollar_amount + fee
        base_bought = dollar_amount / fill_price

        remaining_cash = remaining_cash - total_cost
        total_invested = total_invested + dollar_amount
        total_base_bought = total_base_bought + base_bought
        buy_count = buy_count + 1

        entry_time = datetime.fromtimestamp(int(candle["time"]), tz=timezone.utc)
        ledger.insert_trade_open(
            symbol=symbol,
            mode="backtest",
            entry_time=entry_time,
            entry_price=fill_price,
            entry_order_id=f"DCA-BT-{buy_count}",
            size=base_bought,
            tp_price=0.0,
            sl_price=0.0,
            signal_reasons={"dca_buy": True, "backtest": True},
            strategy="dca",
        )

        current_value = total_base_bought * fill_price
        equity_curve.append(remaining_cash + current_value)

    final_price = float(candles_df.iloc[-1]["close"])
    current_value = total_base_bought * final_price

    if total_invested > 0.0:
        avg_cost = total_invested / total_base_bought if total_base_bought > 0 else 0.0
        unrealized_pnl = current_value - total_invested
        unrealized_pnl_pct = unrealized_pnl / total_invested
    else:
        avg_cost = 0.0
        unrealized_pnl = 0.0
        unrealized_pnl_pct = 0.0

    return {
        "symbol": symbol,
        "buy_count": buy_count,
        "total_invested": total_invested,
        "avg_cost_basis": avg_cost,
        "final_price": final_price,
        "current_value": current_value,
        "unrealized_pnl": unrealized_pnl,
        "unrealized_pnl_pct": unrealized_pnl_pct,
        "remaining_cash": remaining_cash,
        "equity_curve": equity_curve,
    }


def _empty_dca_result() -> Dict:
    """Return a zeroed DCA result dict for when no candles are available."""
    return {
        "symbol": "N/A",
        "buy_count": 0,
        "total_invested": 0.0,
        "avg_cost_basis": 0.0,
        "final_price": 0.0,
        "current_value": 0.0,
        "unrealized_pnl": 0.0,
        "unrealized_pnl_pct": 0.0,
        "remaining_cash": 0.0,
        "equity_curve": [],
    }


# ---------------------------------------------------------------------------
# Grid simulation
# ---------------------------------------------------------------------------


def _simulate_grid(
    config: Config,
    candles_df: pd.DataFrame,
    allocation: float,
    ledger: Ledger,
    fee_pct: float,
) -> Dict:
    """Replay a grid strategy on a candle DataFrame.

    Computes the initial range from the first bb_period_days of daily-resampled
    candles, places buy orders below current price, and simulates fills using
    each bar's high/low.  Completed cycles (buy fill + sell fill) are recorded
    to the ledger.

    Args:
        config: Bot configuration.
        candles_df: OHLCV candles for the Grid symbol.
        allocation: Total USD allocated to the Grid sub-strategy.
        ledger: Ledger for recording trades.
        fee_pct: Taker fee fraction.

    Returns:
        Dict with Grid summary metrics.
    """
    if len(candles_df) == 0:
        return _empty_grid_result()

    candles_df = candles_df.sort_values("time").reset_index(drop=True)
    grid_cfg = config.strategy.grid
    symbol = grid_cfg.symbol
    levels = grid_cfg.levels
    spacing = grid_cfg.spacing_pct
    bb_days = grid_cfg.bb_period_days
    bb_std = grid_cfg.bb_std
    per_level_dollars = allocation / levels

    # Build daily candles for Bollinger Band computation
    daily_df = _resample_to_daily(candles_df)
    bb_input = daily_df.head(bb_days)
    if len(bb_input) < 2:
        bb_input = daily_df

    grid_range = compute_grid_range_from_candles(bb_input, num_std=bb_std)
    lower_bound = grid_range["lower"]
    upper_bound = grid_range["upper"]

    extension_halt_threshold = grid_cfg.extension_halt_threshold
    extension_resume_hours = float(grid_cfg.extension_resume_hours)

    # Compute extension state at first bar before populating pending_buys
    first_price = float(candles_df.iloc[0]["close"])
    half_levels = levels // 2
    buy_levels: List[float] = []
    for i in range(half_levels):
        buy_price = first_price * (1.0 - (i + 1) * spacing)
        if buy_price >= lower_bound:
            buy_levels.append(buy_price)

    first_band_width = upper_bound - lower_bound
    if first_band_width > 0.0:
        first_ext_ratio = (first_price - lower_bound) / first_band_width
    else:
        first_ext_ratio = 0.0
    extension_halted = first_ext_ratio < extension_halt_threshold
    extension_above_lower_since: Optional[float] = None

    # Pending state: level_idx -> buy_price (only for non-halted levels on setup)
    pending_buys: Dict[int, float] = {}
    if not extension_halted:
        pending_buys = {i: buy_levels[i] for i in range(len(buy_levels))}
    pending_sells: Dict[int, Tuple[float, float, int]] = {}
    # pending_sells: level_idx -> (sell_price, buy_price, buy_trade_id)

    completed_cycles = 0
    gross_realized_pnl = 0.0
    total_fees = 0.0
    net_realized_pnl = 0.0
    equity_curve: List[float] = []
    remaining_cash = allocation
    last_calibration_bar = 0
    candles_per_day = max(1, int(86400 / config.candle_granularity_seconds))

    for bar_index in range(len(candles_df)):
        candle = candles_df.iloc[bar_index]
        bar_low = float(candle["low"])
        bar_high = float(candle["high"])
        bar_close = float(candle["close"])
        bar_time = datetime.fromtimestamp(int(candle["time"]), tz=timezone.utc)
        bar_unix = int(candle["time"])

        # Update extension halt state using bar close
        band_width = upper_bound - lower_bound
        if band_width > 0.0:
            ext_ratio = (bar_close - lower_bound) / band_width
        else:
            ext_ratio = 0.0

        if ext_ratio < extension_halt_threshold:
            if not extension_halted:
                extension_halted = True
                extension_above_lower_since = None
        elif extension_halted:
            is_above_lower = bar_close >= lower_bound
            if is_above_lower:
                if extension_above_lower_since is None:
                    extension_above_lower_since = float(bar_unix)
                else:
                    hours_above = (bar_unix - extension_above_lower_since) / 3600.0
                    if hours_above >= extension_resume_hours:
                        extension_halted = False
                        extension_above_lower_since = None
            else:
                extension_above_lower_since = None

        # Daily recalibration: recompute range using data up to this point
        bars_since_cal = bar_index - last_calibration_bar
        is_recal_bar = bars_since_cal >= candles_per_day and bar_index > 0
        if is_recal_bar:
            daily_up_to = _resample_to_daily(candles_df.iloc[:bar_index])
            if len(daily_up_to) >= 2:
                bb_input_now = daily_up_to.tail(bb_days)
                new_range = compute_grid_range_from_candles(bb_input_now, num_std=bb_std)
                lower_bound = new_range["lower"]
                upper_bound = new_range["upper"]
                current_price = bar_close
                for i in range(len(buy_levels)):
                    if i not in pending_sells and not extension_halted:
                        new_buy_price = current_price * (1.0 - (i + 1) * spacing)
                        if new_buy_price >= lower_bound:
                            buy_levels[i] = new_buy_price
                            pending_buys[i] = new_buy_price

            last_calibration_bar = bar_index

        # Check buy fills: a limit buy fills when bar_low <= buy_price
        newly_filled_buys = []
        for level_idx, buy_price in list(pending_buys.items()):
            buy_fills = bar_low <= buy_price
            if buy_fills:
                newly_filled_buys.append((level_idx, buy_price))

        for level_idx, buy_price in newly_filled_buys:
            base_size = per_level_dollars / buy_price
            base_size = math.floor(base_size * 1e8) / 1e8
            entry_fee = buy_price * base_size * fee_pct
            remaining_cash = remaining_cash - (buy_price * base_size + entry_fee)
            total_fees = total_fees + entry_fee

            trade_id = ledger.insert_trade_open(
                symbol=symbol,
                mode="backtest",
                entry_time=bar_time,
                entry_price=buy_price,
                entry_order_id=f"GRID-BT-B-{bar_index}-{level_idx}",
                size=base_size,
                tp_price=0.0,
                sl_price=0.0,
                signal_reasons={"grid_buy": True, "backtest": True},
                strategy="grid",
                grid_level=level_idx,
            )

            sell_price = buy_price * (1.0 + spacing)
            del pending_buys[level_idx]
            pending_sells[level_idx] = (sell_price, buy_price, trade_id)

        # Check sell fills: a limit sell fills when bar_high >= sell_price
        newly_filled_sells = []
        for level_idx, (sell_price, buy_price, buy_trade_id) in list(pending_sells.items()):
            sell_fills = bar_high >= sell_price
            if sell_fills:
                newly_filled_sells.append((level_idx, sell_price, buy_price, buy_trade_id))

        for level_idx, sell_price, buy_price, buy_trade_id in newly_filled_sells:
            base_size = per_level_dollars / buy_price
            base_size = math.floor(base_size * 1e8) / 1e8
            exit_fee = sell_price * base_size * fee_pct
            buy_fee = buy_price * base_size * fee_pct
            round_trip_fees = buy_fee + exit_fee
            gross_pnl = (sell_price - buy_price) * base_size
            net_pnl = gross_pnl - round_trip_fees

            gross_realized_pnl = gross_realized_pnl + gross_pnl
            total_fees = total_fees + exit_fee
            net_realized_pnl = net_realized_pnl + net_pnl
            remaining_cash = remaining_cash + (sell_price * base_size - exit_fee)
            completed_cycles = completed_cycles + 1

            ledger.update_trade_close(
                trade_id=buy_trade_id,
                exit_time=bar_time,
                exit_price=sell_price,
                exit_reason="grid_sell",
                fees_paid=round_trip_fees,
                pnl=net_pnl,
            )

            del pending_sells[level_idx]
            # Rebuy at same level — only if extension halt is not active
            rebuy_price = buy_price
            if rebuy_price >= lower_bound and not extension_halted:
                pending_buys[level_idx] = rebuy_price

        # Track equity: cash + remaining inventory value
        current_price = bar_close
        open_inventory_value = sum(
            (per_level_dollars / buy_price) * current_price
            for _, (_, buy_price, _) in pending_sells.items()
        )
        equity_curve.append(remaining_cash + open_inventory_value)

    return {
        "symbol": symbol,
        "completed_cycles": completed_cycles,
        "gross_realized_pnl": gross_realized_pnl,
        "total_fees": total_fees,
        "net_realized_pnl": net_realized_pnl,
        "remaining_cash": remaining_cash,
        "equity_curve": equity_curve,
    }


def _empty_grid_result() -> Dict:
    """Return a zeroed grid result dict."""
    return {
        "symbol": "N/A",
        "completed_cycles": 0,
        "gross_realized_pnl": 0.0,
        "total_fees": 0.0,
        "net_realized_pnl": 0.0,
        "remaining_cash": 0.0,
        "equity_curve": [],
    }


def _resample_to_daily(candles_df: pd.DataFrame) -> pd.DataFrame:
    """Resample sub-daily candle data to daily OHLCV.

    Uses the candle unix timestamp to group by calendar day.

    Args:
        candles_df: Sub-daily OHLCV DataFrame with a 'time' column (unix seconds).

    Returns:
        Daily OHLCV DataFrame sorted ascending.
    """
    if len(candles_df) == 0:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    df = candles_df.copy()
    df["date"] = df["time"].apply(
        lambda t: datetime.fromtimestamp(int(t), tz=timezone.utc).date().isoformat()
    )
    daily = df.groupby("date").agg(
        time=("time", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    ).reset_index(drop=True)
    daily = daily.sort_values("time").reset_index(drop=True)
    return daily


# ---------------------------------------------------------------------------
# Result printing
# ---------------------------------------------------------------------------


def _print_dca_grid_results(
    console: Console,
    dca_result: Optional[Dict],
    grid_result: Dict,
    starting_equity: float,
    dca_allocation: float,
    grid_allocation: float,
) -> None:
    """Print a formatted DCA + Grid results table to the terminal.

    When dca_result is None (DCA disabled) the DCA table is omitted and the
    combined summary reflects the grid allocation only.

    Args:
        console: Rich console instance.
        dca_result: Dict from _simulate_dca, or None when DCA is disabled.
        grid_result: Dict from _simulate_grid.
        starting_equity: Total starting equity.
        dca_allocation: Dollars allocated to DCA (0 when DCA disabled).
        grid_allocation: Dollars allocated to Grid.
    """
    # DCA table — only when DCA is enabled
    dca_ending = 0.0
    if dca_result is not None:
        dca_table = Table(
            title=f"DCA Results — {dca_result['symbol']}", header_style="bold cyan"
        )
        dca_table.add_column("Metric", style="dim", width=30)
        dca_table.add_column("Value", justify="right")
        dca_table.add_row("Buys Executed", str(dca_result["buy_count"]))
        dca_table.add_row("Total Invested", f"${dca_result['total_invested']:,.2f}")
        dca_table.add_row("Avg Cost Basis", f"${dca_result['avg_cost_basis']:,.2f}")
        dca_table.add_row("Final Price", f"${dca_result['final_price']:,.2f}")
        dca_table.add_row("Current Value", f"${dca_result['current_value']:,.2f}")
        dca_table.add_row(
            "Unrealized PnL",
            f"${dca_result['unrealized_pnl']:+,.2f} "
            f"({dca_result['unrealized_pnl_pct'] * 100:+.1f}%)",
        )
        console.print(dca_table)
        dca_ending = dca_result["remaining_cash"] + dca_result["current_value"]

    # Grid table
    grid_table = Table(
        title=f"Grid Results — {grid_result['symbol']}", header_style="bold cyan"
    )
    grid_table.add_column("Metric", style="dim", width=30)
    grid_table.add_column("Value", justify="right")
    grid_table.add_row("Cycles Completed", str(grid_result["completed_cycles"]))
    grid_table.add_row("Gross Realized PnL", f"${grid_result['gross_realized_pnl']:+,.2f}")
    grid_table.add_row("Total Fees Paid", f"${grid_result['total_fees']:,.2f}")
    grid_table.add_row("Net Realized PnL", f"${grid_result['net_realized_pnl']:+,.2f}")
    console.print(grid_table)

    # Grid ending equity: use the last point on the equity curve (cash + open inventory)
    grid_equity_curve = grid_result.get("equity_curve", [])
    if len(grid_equity_curve) > 0:
        grid_ending = float(grid_equity_curve[-1])
    else:
        grid_ending = grid_result["remaining_cash"]

    ending_equity = dca_ending + grid_ending
    total_return_pct = 0.0
    if starting_equity > 0.0:
        total_return_pct = (ending_equity - starting_equity) / starting_equity * 100.0

    combined_table = Table(title="Combined Summary", header_style="bold green")
    combined_table.add_column("Metric", style="dim", width=30)
    combined_table.add_column("Value", justify="right")
    combined_table.add_row("Starting Equity", f"${starting_equity:,.2f}")
    if dca_allocation > 0.0:
        combined_table.add_row("DCA Allocation", f"${dca_allocation:,.2f}")
    combined_table.add_row("Grid Allocation", f"${grid_allocation:,.2f}")
    combined_table.add_row("Ending Equity (est.)", f"${ending_equity:,.2f}")
    combined_table.add_row("Total Return", f"{total_return_pct:+.2f}%")
    console.print(combined_table)


def _print_scalping_metrics_table(console: Console, metrics: Dict, symbol: str) -> None:
    """Print a formatted scalping metrics table.

    Args:
        console: Rich console instance.
        metrics: Dict from metrics.summary().
        symbol: Trading pair for the title.
    """
    table = Table(
        title=f"Scalping Backtest Results — {symbol}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="dim", width=30)
    table.add_column("Value", justify="right")

    table.add_row("Trades", str(metrics.get("trade_count", 0)))
    table.add_row("Total Return", f"{metrics.get('total_return', 0.0):+.4f}")
    table.add_row("Win Rate", f"{metrics.get('win_rate', 0.0) * 100:.1f}%")
    table.add_row("Profit Factor", f"{metrics.get('profit_factor', 0.0):.2f}")
    table.add_row("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0.0):.3f}")
    table.add_row("Max Drawdown", f"{metrics.get('max_drawdown', 0.0) * 100:.2f}%")
    table.add_row("Avg Trade Duration", f"{metrics.get('avg_duration_minutes', 0.0):.1f} min")

    console.print(table)


# ---------------------------------------------------------------------------
# Scalping helpers (unchanged from original)
# ---------------------------------------------------------------------------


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
