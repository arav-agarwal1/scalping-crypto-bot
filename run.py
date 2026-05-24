"""Entry point for the crypto scalping bot."""

import argparse
import asyncio
import logging
import signal
import sys
from datetime import datetime
from datetime import timezone
from typing import Optional

from rich.console import Console
from rich.table import Table

from src.backtest import BacktestEngine
from src.config import load_config
from src.data_feed import DataFeed
from src.exchange import CoinbaseExchange
from src.executor import Executor
from src.graduation import check_graduation_metrics
from src.ledger import Ledger
from src.metrics import summary as compute_summary
from src.news_feed import NewsFeed
from src.notifier import Notifier
from src.paper_exchange import PaperExchange
from src.risk import RiskManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)
console = Console()

_LOOP_INTERVAL_SECONDS = 5.0
_LEDGER_PATH = "data/trades.db"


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
        "--report",
        action="store_true",
        help="Print current metrics and graduation status without trading",
    )
    return parser.parse_args()


def print_report(ledger: Ledger, console: Console) -> None:
    """Print a human-readable report of current paper-trading metrics.

    Args:
        ledger: Ledger to read trades from.
        console: Rich console for output.
    """
    is_graduated, report = check_graduation_metrics(ledger)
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


def run_backtest(config, ledger: Ledger) -> None:
    """Run the backtest engine.

    Args:
        config: Bot configuration with mode, symbols, etc.
        ledger: Ledger for recording simulated trades.
    """
    engine = BacktestEngine(config, ledger)
    args = parse_args()

    symbols = config.symbols
    lookback_days = args.days

    for symbol in symbols:
        console.print(f"Loading historical candles for {symbol} ({lookback_days} days)...")
        candles_df = engine.load_historical_candles(symbol, lookback_days)

        if len(candles_df) == 0:
            console.print(f"[yellow]No candles loaded for {symbol}, skipping.[/yellow]")
            continue

        engine.run(symbol, candles_df)


async def run_trading_loop(config, ledger: Ledger) -> None:
    """Main async trading loop for paper and live modes.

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

    if args.report:
        print_report(ledger, console)
        return

    if config.mode == "live":
        is_graduated, report = check_graduation_metrics(ledger)
        if not is_graduated:
            print_graduation_report(report)
            console.print(
                "\nLive trading is locked until paper-trading criteria are met."
            )
            console.print("Run with --mode paper to continue paper trading.")
            sys.exit(1)

    if config.mode == "backtest":
        run_backtest(config, ledger)
        return

    asyncio.run(run_trading_loop(config, ledger))


if __name__ == "__main__":
    main()
