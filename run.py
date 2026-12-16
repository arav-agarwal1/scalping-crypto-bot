"""Entry point for the crypto scalping bot."""

import argparse
import asyncio
import logging
import logging.handlers
import os
import signal
import sys
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from rich.console import Console
from rich.table import Table

from src.backtest import BacktestEngine
from src.config import load_config
from src.dca_strategy import DCAStrategy
from src.data_feed import DataFeed
from src.exchange import CoinbaseExchange
from src.executor import Executor
from src.graduation import check_graduation_metrics
from src.grid_strategy import GridStrategy
from src.ledger import Ledger
from src.metrics import summary as compute_summary
from src.news_feed import NewsFeed
from src.notifier import Notifier
from src.paper_exchange import PaperExchange
from src.range_calibrator import RangeCalibrator
from src.risk import RiskManager
from src.risk_guard import DcaGridRiskGuard

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s — %(message)s"
_LOGS_DIR = Path(__file__).parent / "logs"
_LOGS_DIR.mkdir(exist_ok=True)

_root_logger = logging.getLogger()
_root_logger.setLevel(logging.INFO)

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setLevel(logging.INFO)
_console_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
_root_logger.addHandler(_console_handler)

_daily_handler = logging.handlers.TimedRotatingFileHandler(
    filename=str(_LOGS_DIR / "scalper.log"),
    when="midnight",
    utc=True,
    backupCount=30,
)
_daily_handler.suffix = "%Y-%m-%d"
_daily_handler.setLevel(logging.INFO)
_daily_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
_root_logger.addHandler(_daily_handler)

_error_handler = logging.FileHandler(str(_LOGS_DIR / "errors.log"))
_error_handler.setLevel(logging.WARNING)
_error_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
_root_logger.addHandler(_error_handler)

logger = logging.getLogger(__name__)
console = Console()

_LOOP_INTERVAL_SECONDS = 5.0
_LEDGER_PATH = "data/trades.db"
_LIVE_RISK_ENV_VAR = "I_UNDERSTAND_LIVE_RISK"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(
        description="Crypto scalping bot — backtest, paper, or live trading"
    )
    parser.add_argument(
        "--mode",
        choices=["backtest", "paper", "live"],
        default=None,
        help="Trading mode (overrides MODE in .env)",
    )
    parser.add_argument(
        "--symbol",
        default=None,
        help="Comma-separated list of symbols to trade (e.g. BTC-USD,ETH-USD)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Lookback period in days for backtest mode",
    )
    parser.add_argument(
        "--start",
        default=None,
        metavar="YYYY-MM-DD",
        help=(
            "End date for the backtest window (ISO format). "
            "The window covers --days days ending on this date. "
            "Defaults to today if omitted."
        ),
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print current metrics and graduation status without trading",
    )
    parser.add_argument(
        "--i-understand-live-risk",
        dest="i_understand_live_risk",
        action="store_true",
        help=(
            "Required (or env I_UNDERSTAND_LIVE_RISK=yes) to run in live mode: "
            "confirms you accept that real money will be traded"
        ),
    )
    return parser.parse_args()


def live_risk_acknowledged(flag_given: bool, environ=None) -> bool:
    """Return True if the operator explicitly accepted live-trading risk.

    Args:
        flag_given: Whether --i-understand-live-risk was passed.
        environ: Environment mapping (defaults to os.environ).

    Returns:
        True when the flag is set or I_UNDERSTAND_LIVE_RISK=yes.
    """
    if flag_given:
        return True
    if environ is None:
        environ = os.environ
    env_value = str(environ.get(_LIVE_RISK_ENV_VAR, "")).strip().lower()
    return env_value == "yes"


def require_live_risk_acknowledgement(mode: str, flag_given: bool, environ=None) -> None:
    """Exit with a clear message if live mode was requested without acknowledgement.

    Args:
        mode: Resolved trading mode.
        flag_given: Whether --i-understand-live-risk was passed.
        environ: Environment mapping (defaults to os.environ).
    """
    if mode != "live":
        return
    if live_risk_acknowledged(flag_given, environ):
        return
    console.print("[bold red]Live mode places REAL orders with REAL money.[/bold red]")
    console.print(
        "Refusing to start. Re-run with --i-understand-live-risk "
        f"(or set {_LIVE_RISK_ENV_VAR}=yes) once you have read the README live-trading warning."
    )
    sys.exit(2)


def make_price_fn(config):
    """Build a price lookup used to mark open paper positions to market.

    Returns a callable that raises on failure; graduation treats a failure as
    "no price" and fails the return check closed.
    """
    holder = {}

    def _price(symbol: str) -> float:
        if "exchange" not in holder:
            holder["exchange"] = CoinbaseExchange(config)
        return holder["exchange"].get_ticker_price(symbol)

    return _price


def print_report(
    ledger: Ledger,
    console: Console,
    dca_enabled: bool = True,
    price_fn=None,
) -> None:
    """Print a human-readable report of current paper-trading metrics.

    Args:
        ledger: Ledger to read trades from.
        console: Rich console for output.
        dca_enabled: Whether DCA is active (controls which graduation criteria appear).
        price_fn: Price lookup used to mark open positions to market.
    """
    is_graduated, report = check_graduation_metrics(
        ledger, dca_enabled=dca_enabled, price_fn=price_fn
    )
    criteria = report.get("criteria", {})

    table = Table(
        title="Paper Trading Progress Report",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Criterion", style="dim", width=25)
    table.add_column("Current", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Status", justify="center")

    status_symbols = {True: "[green]PASS[/green]", False: "[red]FAIL[/red]"}

    for criterion_name, data in criteria.items():
        current_val = data.get("current_value", 0)
        threshold_val = data.get("threshold", 0)
        passed = data.get("passed", False)
        status_str = status_symbols[passed]

        if isinstance(current_val, float):
            current_str = f"{current_val:.4f}"
        else:
            current_str = str(current_val)

        if isinstance(threshold_val, float):
            threshold_str = f"{threshold_val:.4f}"
        else:
            threshold_str = str(threshold_val)

        table.add_row(criterion_name, current_str, threshold_str, status_str)

    console.print(table)
    if is_graduated:
        console.print("\n[bold green]Status: GRADUATED — live trading is unlocked.[/bold green]")
    else:
        console.print("\n[bold yellow]Status: NOT YET GRADUATED — continue paper trading.[/bold yellow]")


def print_graduation_report(report: dict) -> None:
    """Print graduation failure report to stdout.

    Args:
        report: Report dict from check_graduation_metrics.
    """
    criteria = report.get("criteria", {})
    console.print("\n[bold red]Live trading is LOCKED.[/bold red]")
    console.print("Paper trading has not yet met all graduation criteria:\n")
    for criterion_name, data in criteria.items():
        passed = data.get("passed", False)
        current_val = data.get("current_value", 0)
        threshold_val = data.get("threshold", 0)
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        console.print(
            f"  {status}  {criterion_name}: current={current_val} threshold={threshold_val}"
        )


def run_backtest(
    config,
    ledger: Ledger,
    lookback_days: int = 30,
    end_date: Optional[datetime] = None,
) -> None:
    """Run the backtest engine.

    Routes to DCA+Grid or legacy scalping backtest based on strategy mode.

    Args:
        config: Bot configuration with mode, symbols, etc.
        ledger: Ledger for recording simulated trades.
        lookback_days: Number of historical days to simulate.
        end_date: End of the backtest window (inclusive). Defaults to now.
    """
    engine = BacktestEngine(config, ledger)
    date_label = end_date.date().isoformat() if end_date is not None else "today"

    is_dca_grid_mode = config.strategy.mode == "dca_grid"
    if is_dca_grid_mode:
        dca_symbol = config.strategy.dca.symbol
        # TODO: multi-symbol grid backtest — currently simulates only the first symbol
        grid_symbol = (
            config.strategy.grid.symbols[0].symbol
            if config.strategy.grid.symbols
            else "SOL-USD"
        )
        btc_candles = pd.DataFrame()
        if config.strategy.dca.enabled:
            console.print(
                f"Loading DCA candles ({dca_symbol}, {lookback_days}d ending {date_label})..."
            )
            btc_candles = engine.load_historical_candles(dca_symbol, lookback_days, end_date=end_date)
        console.print(
            f"Loading Grid candles for Grid ({grid_symbol}, {lookback_days}d ending {date_label})..."
        )
        grid_candles = engine.load_historical_candles(grid_symbol, lookback_days, end_date=end_date)

        if len(btc_candles) == 0 and config.strategy.dca.enabled:
            console.print(f"[yellow]No candles loaded for {dca_symbol}.[/yellow]")
        if len(grid_candles) == 0:
            console.print(f"[yellow]No candles loaded for {grid_symbol}.[/yellow]")

        engine.run_dca_grid_backtest(btc_candles, grid_candles)
        return

    for symbol in config.symbols:
        console.print(
            f"Loading historical candles for {symbol} ({lookback_days}d ending {date_label})..."
        )
        candles_df = engine.load_historical_candles(symbol, lookback_days, end_date=end_date)

        if len(candles_df) == 0:
            console.print(f"[yellow]No candles loaded for {symbol}, skipping.[/yellow]")
            continue

        engine.run(symbol, candles_df)


async def heartbeat_loop(
    notifier,
    ledger,
    exchange,
    grid_symbols,
) -> None:
    """Post a Discord heartbeat every 6 hours so the user knows the bot is alive."""
    import logging
    from datetime import datetime, timezone, timedelta

    logger = logging.getLogger(__name__)
    heartbeat_interval_seconds = 6 * 60 * 60

    while True:
        await asyncio.sleep(heartbeat_interval_seconds)
        try:
            usd_balance = exchange.get_balance("USD")

            holdings_value_usd = 0.0
            total_equity = usd_balance
            for sym_alloc in grid_symbols:
                symbol = sym_alloc.symbol
                base_currency = symbol.split("-")[0]
                base_balance = exchange.get_balance(base_currency)
                if base_balance > 0:
                    current_price = exchange.get_latest_price(symbol)
                    position_value = base_balance * current_price
                    holdings_value_usd = holdings_value_usd + position_value
            total_equity = usd_balance + holdings_value_usd

            cutoff_time = datetime.now(timezone.utc) - timedelta(hours=24)
            cycles_last_24h = 0
            for sym_alloc in grid_symbols:
                cycles = ledger.get_grid_cycles_by_symbol(sym_alloc.symbol)
                for cycle in cycles:
                    exit_time_str = cycle.get("exit_time")
                    if exit_time_str is None:
                        continue
                    try:
                        exit_time = datetime.fromisoformat(exit_time_str.replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if exit_time.tzinfo is None:
                        exit_time = exit_time.replace(tzinfo=timezone.utc)
                    if exit_time >= cutoff_time:
                        cycles_last_24h = cycles_last_24h + 1

            timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            message_lines = [
                f"**Time:** {timestamp_str}",
                f"**Equity:** ${total_equity:.2f}",
                f"**USD:** ${usd_balance:.2f}",
                f"**Holdings:** ${holdings_value_usd:.2f}",
                f"**Cycles last 24h:** {cycles_last_24h}",
            ]
            full_message = "\n".join(message_lines)
            await notifier.notify_info(full_message)
            logger.info(f"Heartbeat sent: equity=${total_equity:.2f} cycles_24h={cycles_last_24h}")
        except Exception as e:
            logger.error(f"Heartbeat failed: {e}")


async def run_dca_grid_loop(config, ledger: Ledger) -> None:
    """Concurrent DCA + Grid trading loop for paper and live modes.

    Runs DCAStrategy and GridStrategy as concurrent coroutines via asyncio.gather.
    Shutdown on SIGINT cancels both strategies cleanly.

    Args:
        config: Bot configuration.
        ledger: Ledger for trade recording.
    """
    notifier = Notifier(config.discord_webhook_url)
    news_feed = NewsFeed(config)

    if config.mode == "live":
        exchange = CoinbaseExchange(config)
    else:
        exchange = PaperExchange(config)

    guarded_symbols = []
    if config.strategy.grid.enabled:
        for sym_alloc in config.strategy.grid.symbols:
            guarded_symbols.append(sym_alloc.symbol)
    if config.strategy.dca.enabled:
        guarded_symbols.append(config.strategy.dca.symbol)
    risk_guard = DcaGridRiskGuard(config, exchange, ledger, notifier, guarded_symbols)
    starting_equity = risk_guard.latest_equity

    await news_feed.start()
    await asyncio.sleep(2.0)

    console.print(f"\n[bold green]{config.mode.upper()} DCA+Grid mode started.[/bold green]")
    console.print(f"Starting equity (mark-to-market): ${starting_equity:,.2f}")
    if config.mode == "live":
        console.print(
            f"Live notional cap: ${config.live.max_notional_usd:,.2f}  "
            f"grid capital: ${risk_guard.grid_capital():,.2f}"
        )
    console.print("")

    strategy_coroutines = []

    dca_enabled = config.strategy.dca.enabled
    if dca_enabled:
        dca_strategy = DCAStrategy(
            config, exchange, news_feed, ledger, notifier, risk_guard=risk_guard
        )
        strategy_coroutines.append(dca_strategy.run())
        console.print(
            f"[dim]DCA: {config.strategy.dca.symbol} "
            f"${config.strategy.dca.dollar_amount} every {config.strategy.dca.interval_hours}h[/dim]"
        )

    grid_strategy = None
    grid_enabled = config.strategy.grid.enabled
    if grid_enabled:
        range_calibrator = RangeCalibrator(config, exchange)
        grid_strategy = GridStrategy(
            config,
            exchange,
            news_feed,
            ledger,
            notifier,
            range_calibrator,
            risk_guard=risk_guard,
        )
        strategy_coroutines.append(grid_strategy.run())
        for sym_alloc in config.strategy.grid.symbols:
            console.print(
                f"[dim]Grid: {sym_alloc.symbol} {sym_alloc.allocation_pct * 100:.0f}% "
                f"{config.strategy.grid.levels} levels @ "
                f"{config.strategy.grid.spacing_pct * 100:.1f}% spacing[/dim]"
            )

    if isinstance(exchange, PaperExchange):
        strategy_coroutines.append(exchange._fill_check_loop())

    grid_enabled = config.strategy.grid.enabled
    if grid_enabled:
        strategy_coroutines.append(
            heartbeat_loop(notifier, ledger, exchange, config.strategy.grid.symbols)
        )

    if len(strategy_coroutines) == 0:
        console.print("[yellow]No strategies enabled in config — nothing to run.[/yellow]")
        await news_feed.stop()
        return

    strategy_coroutines.append(risk_guard.run())

    try:
        await asyncio.gather(*strategy_coroutines)
    except asyncio.CancelledError:
        logger.info("DCA+Grid strategies cancelled — shutting down")
    finally:
        shutdown_grid_orders(grid_strategy)
        risk_guard.record_final_snapshot()
        await news_feed.stop()
        console.print("[bold]DCA+Grid bot shut down.[/bold]")


def shutdown_grid_orders(grid_strategy) -> None:
    """Cancel the grid's resting orders on shutdown and report any left behind.

    Args:
        grid_strategy: The running GridStrategy, or None if the grid is disabled.
    """
    if grid_strategy is None:
        return
    left_open = grid_strategy.cancel_all_resting_orders()
    if len(left_open) == 0:
        logger.info("Shutdown: all resting grid orders cancelled")
        console.print("Shutdown: all resting grid orders cancelled.")
        return
    logger.warning(
        "Shutdown: %d resting order(s) could NOT be cancelled — check the exchange "
        "manually:\n  %s",
        len(left_open),
        "\n  ".join(left_open),
    )
    console.print(
        f"[bold red]{len(left_open)} resting order(s) could not be cancelled — "
        "check your exchange account:[/bold red]"
    )
    for description in left_open:
        console.print(f"  {description}")


async def run_trading_loop(config, ledger: Ledger) -> None:
    """Main async trading loop for paper and live modes (legacy scalping).

    Args:
        config: Bot configuration.
        ledger: Ledger for trade recording.
    """
    notifier = Notifier(config.discord_webhook_url)
    data_feed = DataFeed(config)
    news_feed = NewsFeed(config)

    if config.mode == "live":
        exchange = CoinbaseExchange(config)
    else:
        exchange = PaperExchange(config)

    starting_equity = exchange.get_balance("USD")
    risk_manager = RiskManager(config, starting_equity=starting_equity)
    executor = Executor(config, exchange, ledger, risk_manager, notifier)

    shutdown_event = asyncio.Event()
    active_tasks = []

    def _handle_sigint() -> None:
        """Signal handler to trigger graceful shutdown."""
        logger.info("SIGINT received — initiating graceful shutdown")
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, _handle_sigint)

    data_feed_task = asyncio.create_task(data_feed.start())
    active_tasks.append(data_feed_task)

    await news_feed.start()

    await asyncio.sleep(3.0)

    console.print(f"\n[bold green]{config.mode.upper()} mode started.[/bold green]")
    console.print(f"Symbols: {config.symbols}")
    console.print(f"Starting equity: {starting_equity:.2f}\n")

    last_midnight_date = datetime.now(tz=timezone.utc).date()

    try:
        while not shutdown_event.is_set():
            await asyncio.sleep(_LOOP_INTERVAL_SECONDS)

            current_utc_date = datetime.now(tz=timezone.utc).date()
            is_new_day = current_utc_date != last_midnight_date
            if is_new_day:
                current_equity = exchange.get_balance("USD")
                risk_manager.reset_for_new_day(current_equity)
                ledger.record_daily_equity(
                    equity_date=last_midnight_date,
                    mode=config.mode,
                    starting_equity=starting_equity,
                    ending_equity=current_equity,
                    realized_pnl=risk_manager.realized_pnl_today,
                    trade_count=risk_manager.trades_today,
                )
                last_midnight_date = current_utc_date
                starting_equity = current_equity
                logger.info("New day started. Equity reset to %.2f", current_equity)

            current_equity = exchange.get_balance("USD")
            can_open, reason = risk_manager.can_open_position(current_equity)
            if not can_open:
                console.print(f"[yellow]Circuit breaker: {reason}[/yellow]")
                await notifier.notify_circuit_breaker(reason)
                continue

            already_has_position = executor.has_open_position()
            if already_has_position:
                console.print("[dim]Position already open — waiting for exit...[/dim]")
                continue

            for symbol in config.symbols:
                from src.signals import should_enter_long
                signal, reasons = should_enter_long(symbol, data_feed, news_feed, config)
                if signal:
                    console.print(f"[bold green]Entry signal for {symbol}![/bold green]")
                    position_task = asyncio.create_task(
                        executor.open_and_manage_position(symbol, data_feed, reasons)
                    )
                    active_tasks.append(position_task)
                    break
                else:
                    failing_conditions = [k for k, v in reasons.items() if not v]
                    console.print(
                        f"[dim]{symbol}: no signal. Failing: {', '.join(failing_conditions)}[/dim]"
                    )

    finally:
        shutdown_event.set()
        for task in active_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        await data_feed.stop()
        await news_feed.stop()

        final_equity = exchange.get_balance("USD")
        final_date = datetime.now(tz=timezone.utc).date()
        paper_trades = ledger.get_all_trades(mode=config.mode)
        completed = [t for t in paper_trades if t.get("pnl") is not None]
        today_trades = [
            t for t in completed
            if t.get("exit_time", "").startswith(final_date.isoformat())
        ]
        today_pnl = sum(t["pnl"] for t in today_trades)
        ledger.record_daily_equity(
            equity_date=final_date,
            mode=config.mode,
            starting_equity=starting_equity,
            ending_equity=final_equity,
            realized_pnl=today_pnl,
            trade_count=len(today_trades),
        )
        console.print("[bold]Bot shut down cleanly.[/bold]")


def main() -> None:
    """Main entry point. Parses args, validates config, routes to the right mode."""
    args = parse_args()
    config = load_config(args)
    ledger = Ledger(_LEDGER_PATH)

    dca_enabled = config.strategy.dca.enabled

    if args.report:
        print_report(ledger, console, dca_enabled=dca_enabled, price_fn=make_price_fn(config))
        return

    require_live_risk_acknowledgement(config.mode, args.i_understand_live_risk)

    if config.mode == "live":
        is_graduated, report = check_graduation_metrics(
            ledger, dca_enabled=dca_enabled, price_fn=make_price_fn(config)
        )
        if not is_graduated:
            print_graduation_report(report)
            console.print(
                "\nLive trading is locked until paper-trading criteria are met."
            )
            console.print("Run with --mode paper to continue paper trading.")
            sys.exit(1)

    if config.mode == "backtest":
        end_date: Optional[datetime] = None
        if args.start is not None:
            try:
                end_date = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
            except ValueError:
                console.print(f"[red]Invalid --start date '{args.start}'. Use YYYY-MM-DD format.[/red]")
                sys.exit(1)
        run_backtest(config, ledger, lookback_days=args.days, end_date=end_date)
        return

    is_dca_grid = config.strategy.mode == "dca_grid"
    if is_dca_grid:
        asyncio.run(run_dca_grid_loop(config, ledger))
    else:
        asyncio.run(run_trading_loop(config, ledger))


if __name__ == "__main__":
    main()
