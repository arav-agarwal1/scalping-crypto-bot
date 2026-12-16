"""Dollar-Cost Averaging sub-strategy.

Buys a fixed dollar amount of the configured ticker every interval_hours.
Sentiment is checked before each buy; bad news pauses the purchase and
resumes automatically after resume_after_clear_hours of clear sentiment.
"""

import asyncio
import logging
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import Optional
from typing import Tuple

from src.config import Config
from src.config import DCAConfig
from src.ledger import Ledger
from src.notifier import Notifier
from src.signals import should_dca_buy

logger = logging.getLogger(__name__)


class DCAStrategy:
    """Executes periodic dollar-cost-average buys on the configured symbol.

    The strategy never sells automatically.  Position is held until the
    operator manually exits.  Unrealized PnL is tracked via get_position_summary().
    """

    def __init__(
        self,
        config: Config,
        exchange,
        news_feed,
        ledger: Ledger,
        notifier: Notifier,
        risk_guard=None,
    ) -> None:
        """Initialize the DCA strategy.

        Args:
            config: Bot configuration.  The DCA parameters are read from
                    config.strategy.dca.
            exchange: Exchange instance with market_buy(symbol, dollar_amount)
                      and get_latest_price(symbol) methods.
            news_feed: NewsFeed instance for sentiment gating.
            ledger: Ledger for recording every buy.
            notifier: Notifier for Discord alerts on pause/resume events.
            risk_guard: DcaGridRiskGuard checked before every buy (drawdown halt,
                live notional cap).  Required in live mode.

        Raises:
            ValueError: If mode is live and no risk_guard is supplied.
        """
        if config.mode == "live" and risk_guard is None:
            raise ValueError("DCAStrategy refuses to run in live mode without a risk guard")
        self.config = config
        self.dca_config: DCAConfig = config.strategy.dca
        self.exchange = exchange
        self.news_feed = news_feed
        self.ledger = ledger
        self.notifier = notifier
        self.risk_guard = risk_guard

        self._total_invested: float = 0.0
        self._total_base_bought: float = 0.0
        self._buy_count: int = 0
        self._last_pause_time: Optional[datetime] = None
        self._consecutive_clear_hours: float = 0.0
        self._running: bool = False

    async def run(self) -> None:
        """Main loop — waits for the next scheduled interval then executes a buy.

        Runs until cancelled.  Sleeps for interval_hours between buys.
        The sleep is in small increments so SIGINT cancellation is responsive.
        """
        self._running = True
        symbol = self.dca_config.symbol
        interval_seconds = self.dca_config.interval_hours * 3600

        logger.info(
            "DCA strategy started: symbol=%s interval=%dh dollar_amount=%.2f",
            symbol,
            self.dca_config.interval_hours,
            self.dca_config.dollar_amount,
        )

        try:
            while self._running:
                await self._execute_buy()
                await self._sleep_with_cancellation(interval_seconds)
        except asyncio.CancelledError:
            logger.info("DCA strategy cancelled cleanly")
            raise

    async def _execute_buy(self) -> None:
        """Attempt one scheduled DCA buy after sentiment gating.

        Logs and sends Discord alerts when pausing or resuming.
        """
        symbol = self.dca_config.symbol
        dollar_amount = self.dca_config.dollar_amount

        buy_ok, reason = self._is_sentiment_clear()
        if not buy_ok:
            is_new_pause = self._last_pause_time is None
            if is_new_pause:
                self._last_pause_time = datetime.now(tz=timezone.utc)
                logger.info("DCA paused for %s: %s", symbol, reason)
                await self.notifier.notify_info(f"DCA paused — {symbol}: {reason}")
            else:
                logger.debug("DCA still paused for %s: %s", symbol, reason)
            return

        was_paused = self._last_pause_time is not None
        if was_paused:
            self._last_pause_time = None
            logger.info("DCA resumed for %s", symbol)
            await self.notifier.notify_info(f"DCA resumed — {symbol}: {reason}")

        if self.risk_guard is not None:
            risk_ok, risk_reason = self.risk_guard.check_buy(
                symbol, dollar_amount, is_grid=False
            )
            if not risk_ok:
                logger.warning("DCA buy skipped for %s — risk: %s", symbol, risk_reason)
                return

        try:
            fill_price, base_bought, fee = self.exchange.market_buy(symbol, dollar_amount)
        except Exception as exc:
            logger.error("DCA market buy failed for %s: %s", symbol, exc)
            return

        self._total_invested = self._total_invested + dollar_amount
        self._total_base_bought = self._total_base_bought + base_bought
        self._buy_count = self._buy_count + 1

        entry_time = datetime.now(tz=timezone.utc)
        self.ledger.insert_trade_open(
            symbol=symbol,
            mode=self.config.mode,
            entry_time=entry_time,
            entry_price=fill_price,
            entry_order_id=f"DCA-{self._buy_count}",
            size=base_bought,
            tp_price=0.0,
            sl_price=0.0,
            signal_reasons={"dca_buy": True},
            strategy="dca",
        )

        logger.info(
            "DCA buy #%d: symbol=%s amount=%.2f price=%.4f size=%.8f fee=%.4f",
            self._buy_count,
            symbol,
            dollar_amount,
            fill_price,
            base_bought,
            fee,
        )

    def _is_sentiment_clear(self) -> Tuple[bool, str]:
        """Check sentiment and return (is_clear, reason).

        Returns:
            Tuple of (should_proceed, human-readable reason).
        """
        return should_dca_buy(
            symbol=self.dca_config.symbol,
            news_feed=self.news_feed,
            last_pause_time=self._last_pause_time,
            pause_threshold=self.dca_config.sentiment_pause_threshold,
            lookback_minutes=self.dca_config.sentiment_lookback_minutes,
            resume_after_clear_hours=self.dca_config.resume_after_clear_hours,
        )

    def get_position_summary(self) -> Dict:
        """Return a snapshot of the current DCA position.

        Queries the exchange for the current price to compute unrealized PnL.

        Returns:
            Dict with keys: symbol, total_invested, total_base_bought, buy_count,
            avg_cost_basis, current_price, current_value, unrealized_pnl,
            unrealized_pnl_pct.
        """
        symbol = self.dca_config.symbol
        current_price = 0.0
        try:
            current_price = self.exchange.get_latest_price(symbol)
        except Exception as exc:
            logger.warning("Could not fetch price for DCA summary: %s", exc)

        if self._total_base_bought > 0.0:
            avg_cost_basis = self._total_invested / self._total_base_bought
        else:
            avg_cost_basis = 0.0

        current_value = self._total_base_bought * current_price
        unrealized_pnl = current_value - self._total_invested

        if self._total_invested > 0.0:
            unrealized_pnl_pct = unrealized_pnl / self._total_invested
        else:
            unrealized_pnl_pct = 0.0

        return {
            "symbol": symbol,
            "total_invested": self._total_invested,
            "total_base_bought": self._total_base_bought,
            "buy_count": self._buy_count,
            "avg_cost_basis": avg_cost_basis,
            "current_price": current_price,
            "current_value": current_value,
            "unrealized_pnl": unrealized_pnl,
            "unrealized_pnl_pct": unrealized_pnl_pct,
        }

    async def _sleep_with_cancellation(self, total_seconds: float) -> None:
        """Sleep for total_seconds in 10-second chunks to stay SIGINT-responsive.

        Args:
            total_seconds: Total seconds to sleep.
        """
        chunk_seconds = 10.0
        remaining = total_seconds
        while remaining > 0.0:
            sleep_duration = min(chunk_seconds, remaining)
            await asyncio.sleep(sleep_duration)
            remaining = remaining - sleep_duration
