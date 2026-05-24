"""Discord webhook notifications for trade events."""

import logging
from typing import Dict
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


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

    async def notify_daily_summary(self, summary_date: str, metrics: Dict) -> None:
        """Send a daily metrics summary embed.

        Args:
            summary_date: ISO date string for the trading day.
            metrics: Dict from metrics.summary() plus equity fields.
        """
        trade_count = metrics.get("trade_count", 0)
        total_ret = metrics.get("total_return", 0.0)
        win_pct = metrics.get("win_rate", 0.0) * 100.0
        sharpe = metrics.get("sharpe_ratio", 0.0)
        max_dd = metrics.get("max_drawdown", 0.0) * 100.0

        total_ret_sign = "+" if total_ret >= 0.0 else ""
        description = (
            f"**Date:** {summary_date}\n"
            f"**Trades:** {trade_count}\n"
            f"**PnL:** {total_ret_sign}{total_ret:.4f}\n"
            f"**Win Rate:** {win_pct:.1f}%\n"
            f"**Sharpe:** {sharpe:.2f}\n"
            f"**Max Drawdown:** {max_dd:.2f}%"
        )
        await self._post_embed(
            title=f"Daily Summary — {summary_date}",
            description=description,
            color=0x95A5A6,
        )
