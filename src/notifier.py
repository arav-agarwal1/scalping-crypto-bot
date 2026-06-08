"""Discord webhook notifications for trade events."""

import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

_CALIB_SUPPRESS_WINDOW_SECONDS = 60.0
_CALIB_SUPPRESS_FAILURES_THRESHOLD = 3
_CALIB_SUPPRESS_DURATION_MINUTES = 30


def _sentiment_color(pnl: Optional[float]) -> int:
    """Return a Discord embed color integer based on PnL.

    Args:
        pnl: Realized PnL. Positive → green, negative → red, None → blue.

    Returns:
        Integer color code for the Discord embed.
    """
    if pnl is None:
        return 0x3498DB
    if pnl > 0.0:
        return 0x2ECC71
    return 0xE74C3C


class Notifier:
    """Sends trade alerts and status messages to a Discord webhook."""

    def __init__(self, webhook_url: str) -> None:
        """Initialize the notifier.

        Args:
            webhook_url: Full Discord webhook URL.
        """
        self.webhook_url = webhook_url
        # Per-symbol state for calibration failure rate-limiting.
        # Keys are symbol strings; values are dicts with 'recent_failures' and 'suppressed_until'.
        self._calib_fail_state: Dict[str, Dict] = {}

    async def _post_embed(self, title: str, description: str, color: int) -> None:
        """Send a single embed to the Discord webhook.

        Logs failures and continues — webhook errors must not crash the bot.

        Args:
            title: Embed title string.
            description: Embed body text.
            color: Integer color code.
        """
        payload = {
            "embeds": [
                {
                    "title": title,
                    "description": description,
                    "color": color,
                }
            ]
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.webhook_url, json=payload) as response:
                    if response.status not in (200, 204):
                        response_text = await response.text()
                        logger.warning(
                            "Discord webhook returned status %d: %s",
                            response.status,
                            response_text,
                        )
        except Exception as exc:
            logger.error("Failed to post Discord notification: %s", str(exc))

    async def notify_trade_open(self, trade: Dict) -> None:
        """Send a blue embed announcing a new trade entry.

        Args:
            trade: Dict containing symbol, entry_price, size, tp_price, sl_price, mode.
        """
        symbol = trade.get("symbol", "?")
        entry_price = trade.get("entry_price", 0.0)
        size = trade.get("size", 0.0)
        tp_price = trade.get("tp_price", 0.0)
        sl_price = trade.get("sl_price", 0.0)
        mode = trade.get("mode", "?")

        description = (
            f"**Mode:** {mode}\n"
            f"**Symbol:** {symbol}\n"
            f"**Entry:** {entry_price:.4f}\n"
            f"**Size:** {size:.8f}\n"
            f"**Take-Profit:** {tp_price:.4f}\n"
            f"**Stop-Loss:** {sl_price:.4f}"
        )
        await self._post_embed(
            title=f"OPEN — {symbol}",
            description=description,
            color=0x3498DB,
        )

    async def notify_trade_close(self, trade: Dict) -> None:
        """Send a green (profit) or red (loss) embed when a trade closes.

        Args:
            trade: Dict containing symbol, exit_price, pnl, exit_reason, fees_paid, mode.
        """
        symbol = trade.get("symbol", "?")
        exit_price = trade.get("exit_price", 0.0)
        pnl = trade.get("pnl", 0.0)
        exit_reason = trade.get("exit_reason", "?")
        fees_paid = trade.get("fees_paid", 0.0)
        mode = trade.get("mode", "?")

        pnl_sign = "+" if pnl >= 0.0 else ""
        description = (
            f"**Mode:** {mode}\n"
            f"**Symbol:** {symbol}\n"
            f"**Exit:** {exit_price:.4f}\n"
            f"**PnL:** {pnl_sign}{pnl:.4f}\n"
            f"**Fees:** {fees_paid:.4f}\n"
            f"**Reason:** {exit_reason}"
        )
        color = _sentiment_color(pnl)
        await self._post_embed(
            title=f"CLOSE — {symbol}",
            description=description,
            color=color,
        )

    async def notify_circuit_breaker(self, reason: str) -> None:
        """Send a yellow embed when a circuit breaker halts trading.

        Args:
            reason: Human-readable explanation of which breaker fired.
        """
        await self._post_embed(
            title="CIRCUIT BREAKER TRIPPED",
            description=reason,
            color=0xF1C40F,
        )

    async def notify_error(self, error_msg: str) -> None:
        """Send a red urgent embed for critical errors.

        Args:
            error_msg: Description of the error.
        """
        await self._post_embed(
            title="ERROR — URGENT",
            description=error_msg,
            color=0xE74C3C,
        )

    async def notify_info(self, message: str) -> None:
        """Send a blue informational embed for status updates.

        Args:
            message: Human-readable status message.
        """
        await self._post_embed(
            title="INFO",
            description=message,
            color=0x3498DB,
        )

    async def notify_grid_setup(
        self,
        symbol: str,
        lower: float,
        upper: float,
        current_price: float,
        buys_placed: int,
    ) -> None:
        """Send a green embed summarising a completed grid initialisation.

        Args:
            symbol: Trading pair for the grid.
            lower: Lower Bollinger Band bound used as the grid floor.
            upper: Upper Bollinger Band bound used as the grid ceiling.
            current_price: Market price at calibration time.
            buys_placed: Number of limit buy orders successfully placed.
        """
        description = (
            f"**Symbol:** {symbol}\n"
            f"**BB Range:** {lower:.4f} – {upper:.4f}\n"
            f"**Current Price:** {current_price:.4f}\n"
            f"**Buy Orders Placed:** {buys_placed}"
        )
        await self._post_embed(
            title=f"GRID INITIALISED — {symbol}",
            description=description,
            color=0x2ECC71,
        )

    async def notify_grid_multi_start(self, symbol_summaries: List[Dict]) -> None:
        """Send a single summary embed when the multi-symbol grid bot starts.

        Args:
            symbol_summaries: List of dicts with keys symbol, allocation_pct,
                equity, active_buys, and optionally lower/upper.
        """
        lines = []
        for entry in symbol_summaries:
            symbol = entry.get("symbol", "?")
            alloc_pct = entry.get("allocation_pct", 0.0) * 100.0
            equity = entry.get("equity", 0.0)
            buys = entry.get("active_buys", 0)
            lower = entry.get("lower")
            upper = entry.get("upper")
            if lower is not None and upper is not None:
                range_str = f"{lower:.2f}–{upper:.2f}"
            else:
                range_str = "calibrating…"
            lines.append(
                f"**{symbol}** {alloc_pct:.0f}% (${equity:,.0f}) | "
                f"range {range_str} | buys {buys}"
            )
        description = "\n".join(lines)
        await self._post_embed(
            title="GRID STARTED — multi-symbol",
            description=description,
            color=0x2ECC71,
        )

    async def notify_grid_buy_fill(
        self,
        symbol: str,
        level: int,
        price: float,
        size: float,
    ) -> None:
        """Send a blue embed when a grid buy order fills.

        Args:
            symbol: Trading pair.
            level: Grid level index.
            price: Fill price.
            size: Fill size in base currency.
        """
        description = (
            f"**Level:** {level}\n"
            f"**Price:** {price:.4f}\n"
            f"**Size:** {size:.8f}"
        )
        await self._post_embed(
            title=f"BUY FILLED — {symbol} @ ${price:.2f}",
            description=description,
            color=0x3498DB,
        )

    async def notify_grid_cycle_complete(
        self,
        symbol: str,
        level: int,
        net_pnl: float,
    ) -> None:
        """Send a green/red embed when a grid buy+sell cycle completes.

        Args:
            symbol: Trading pair.
            level: Grid level index.
            net_pnl: Net profit/loss after fees.
        """
        pnl_sign = "+" if net_pnl >= 0.0 else ""
        color = 0x2ECC71 if net_pnl >= 0.0 else 0xE74C3C
        description = f"**Level:** {level}\n**Net PnL:** {pnl_sign}{net_pnl:.4f}"
        await self._post_embed(
            title=f"CYCLE COMPLETE — {symbol} {pnl_sign}${net_pnl:.2f}",
            description=description,
            color=color,
        )

    async def notify_calibration_failure(self, symbol: str, reason: str) -> None:
        """Send a calibration failure alert, rate-limited per symbol.

        After 3 failures within 60 seconds for the same symbol, further
        notifications are suppressed for 30 minutes to avoid phone spam.
        The retry logic itself is never suppressed — only the Discord alert.

        Args:
            symbol: Trading pair that failed calibration.
            reason: Human-readable description of the failure.
        """
        now = datetime.now(tz=timezone.utc)
        state = self._calib_fail_state.setdefault(
            symbol,
            {"recent_failures": [], "suppressed_until": None},
        )

        suppressed_until: Optional[datetime] = state["suppressed_until"]
        if suppressed_until is not None:
            if now < suppressed_until:
                logger.info(
                    "Calibration failure alert suppressed for %s until %s",
                    symbol,
                    suppressed_until.isoformat(),
                )
                return
            state["suppressed_until"] = None
            state["recent_failures"] = []

        state["recent_failures"].append(now)
        state["recent_failures"] = [
            t for t in state["recent_failures"]
            if (now - t).total_seconds() <= _CALIB_SUPPRESS_WINDOW_SECONDS
        ]

        if len(state["recent_failures"]) >= _CALIB_SUPPRESS_FAILURES_THRESHOLD:
            state["suppressed_until"] = now + timedelta(
                minutes=_CALIB_SUPPRESS_DURATION_MINUTES
            )
            logger.warning(
                "Calibration failure alerts for %s will be suppressed for %d minutes "
                "(%d failures in %ds window)",
                symbol,
                _CALIB_SUPPRESS_DURATION_MINUTES,
                len(state["recent_failures"]),
                int(_CALIB_SUPPRESS_WINDOW_SECONDS),
            )

        await self.notify_error(
            f"Grid calibration failed — {symbol}: {reason}"
        )

    async def notify_daily_summary(self, summary_date: str, metrics: Dict) -> None:
        """Send a daily metrics summary embed.

        Renders the core trade metrics, then appends regime-engine tracking
        lines (per-symbol regime, time-in-market vs cash, realised vs unrealised
        PnL, rolling peak equity) when those optional keys are present.

        Args:
            summary_date: ISO date string for the trading day.
            metrics: Dict from metrics.summary() plus optional engine fields:
                regimes (Dict[str, str]), time_in_market_pct, realized_pnl,
                unrealized_pnl, peak_equity.
        """
        trade_count = metrics.get("trade_count", 0)
        total_ret = metrics.get("total_return", 0.0)
        win_pct = metrics.get("win_rate", 0.0) * 100.0
        max_dd = metrics.get("max_drawdown", 0.0) * 100.0

        total_ret_sign = "+" if total_ret >= 0.0 else ""
        core_lines = [
            f"**Date:** {summary_date}",
            f"**Trades:** {trade_count}",
            f"**Realized PnL:** {total_ret_sign}{total_ret:.4f}",
            f"**Win Rate:** {win_pct:.1f}%",
            f"**Max Drawdown:** {max_dd:.2f}%",
        ]

        engine_lines = self._build_engine_summary_lines(metrics)
        description = "\n".join(core_lines + engine_lines)

        await self._post_embed(
            title=f"Daily Summary — {summary_date}",
            description=description,
            color=0x95A5A6,
        )

    def _build_engine_summary_lines(self, metrics: Dict) -> List[str]:
        """Build the optional regime-engine lines for the daily summary.

        Args:
            metrics: The metrics dict passed to notify_daily_summary.

        Returns:
            A list of formatted lines for any engine fields that are present.
        """
        lines: List[str] = []

        regimes = metrics.get("regimes")
        if regimes is not None:
            regime_text = ", ".join(f"{sym}={label}" for sym, label in sorted(regimes.items()))
            lines.append(f"**Regimes:** {regime_text}")

        time_in_market = metrics.get("time_in_market_pct")
        if time_in_market is not None:
            in_market_pct = time_in_market * 100.0
            in_cash_pct = (1.0 - time_in_market) * 100.0
            lines.append(f"**Time in Market:** {in_market_pct:.1f}% (cash {in_cash_pct:.1f}%)")

        unrealized = metrics.get("unrealized_pnl")
        if unrealized is not None:
            unrealized_sign = "+" if unrealized >= 0.0 else ""
            lines.append(f"**Unrealized PnL:** {unrealized_sign}{unrealized:.4f}")

        peak = metrics.get("peak_equity")
        if peak is not None:
            lines.append(f"**Peak Equity:** ${peak:,.2f}")

        return lines
