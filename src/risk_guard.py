"""Buy-side risk gate for the paper/live DCA+Grid loop.

Wraps a RiskManager and enforces, before every grid or DCA buy:

- the total drawdown halt (mark-to-market equity vs. session peak, latched),
- the daily grid-buy cap (grid buy fills per UTC day),
- the per-ticker exposure cap,
- in live mode, the hard cap on total deployed capital (live.max_notional_usd).

It also owns the UTC day rollover (resetting daily counters) and writes
mark-to-market daily equity snapshots to the ledger so the graduation
drawdown check has real data in dca_grid mode.
"""

import asyncio
import logging
from datetime import date
from datetime import datetime
from datetime import timezone
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from src.config import Config
from src.ledger import Ledger
from src.risk import RiskManager

logger = logging.getLogger(__name__)

_REFRESH_INTERVAL_SECONDS = 60.0


class DcaGridRiskGuard:
    """Risk gate shared by GridStrategy and DCAStrategy."""

    def __init__(
        self,
        config: Config,
        exchange,
        ledger: Ledger,
        notifier,
        symbols: List[str],
        now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        """Create the guard and take the initial mark-to-market equity reading.

        Args:
            config: Bot configuration.
            exchange: Exchange (PaperExchange or CoinbaseExchange).
            ledger: Ledger used for daily equity snapshots.
            notifier: Notifier used for circuit-breaker alerts.
            symbols: Every symbol the bot may hold (grid symbols + DCA symbol).
            now_fn: Clock override for tests; defaults to UTC now.
        """
        self.config = config
        self.exchange = exchange
        self.ledger = ledger
        self.notifier = notifier
        self.symbols = []
        for symbol in symbols:
            if symbol not in self.symbols:
                self.symbols.append(symbol)
        if now_fn is None:
            now_fn = _utc_now
        self._now_fn = now_fn

        self._resting_buy_provider: Optional[Callable[[], Dict[str, float]]] = None
        self.halted = False
        self.halt_reason = ""
        self.daily_cap_reached = False

        self.latest_prices: Dict[str, float] = {}
        self.latest_holdings_value: Dict[str, float] = {}
        # Symbols with a non-zero balance but no price at the last equity read.
        self.unpriced_symbols: List[str] = []
        starting_equity = self.compute_equity()
        self.latest_equity = starting_equity
        self.session_starting_equity = starting_equity
        self.risk_manager = RiskManager(config, starting_equity=starting_equity)
        self.current_day: date = self._now_fn().date()

        logger.info(
            "Risk guard online: mode=%s equity=%.2f drawdown_halt=%.1f%% "
            "max_grid_buys_per_day=%d per_ticker_cap=%.1f%%",
            config.mode,
            starting_equity,
            config.strategy.risk.total_drawdown_halt_pct * 100.0,
            config.strategy.risk.max_grid_buys_per_day,
            config.strategy.risk.per_ticker_exposure_cap_pct * 100.0,
        )
        if config.mode == "live":
            logger.info(
                "Live limits: max_notional_usd=%.2f capital_allocation_pct=%.2f",
                config.live.max_notional_usd,
                config.live.capital_allocation_pct,
            )

    # -----------------------------------------------------------------------
    # Equity
    # -----------------------------------------------------------------------

    def register_resting_buy_provider(self, provider: Callable[[], Dict[str, float]]) -> None:
        """Register a callable returning {symbol: notional of resting buy orders}.

        Args:
            provider: Zero-argument callable, usually GridStrategy.get_resting_buy_notional.
        """
        self._resting_buy_provider = provider

    def _read_balances(self) -> Dict[str, float]:
        """Return {currency: balance} for USD and every tracked coin.

        Uses one get_total_balances() call (available + held) when the exchange
        offers it, so resting orders do not hide reserved funds; otherwise falls
        back to get_balance per currency (PaperExchange does not reserve funds).
        """
        currencies = ["USD"]
        for symbol in self.symbols:
            currencies.append(symbol.split("-")[0])
        balances: Dict[str, float] = {}
        if hasattr(self.exchange, "get_total_balances"):
            all_balances = self.exchange.get_total_balances()
            for currency in currencies:
                balances[currency] = float(all_balances.get(currency, 0.0))
            return balances
        for currency in currencies:
            balances[currency] = float(self.exchange.get_balance(currency))
        return balances

    def compute_equity(self) -> float:
        """Mark-to-market equity: USD + every tracked coin at its current price.

        Also refreshes latest_prices and latest_holdings_value.  If a price cannot
        be fetched for a held coin, the last known price is used; if none is
        known, the coin is valued at zero (understating equity, which can only
        make the drawdown halt fire earlier, never later).

        Returns:
            Total equity in USD.
        """
        balances = self._read_balances()
        unpriced: List[str] = []
        usd_balance = balances.get("USD", 0.0)
        total_equity = usd_balance
        for symbol in self.symbols:
            base_currency = symbol.split("-")[0]
            base_balance = balances.get(base_currency, 0.0)
            if base_balance <= 0.0:
                self.latest_holdings_value[symbol] = 0.0
                continue
            price: Optional[float] = None
            try:
                price = float(self.exchange.get_latest_price(symbol))
                self.latest_prices[symbol] = price
            except Exception as exc:
                price = self.latest_prices.get(symbol)
                logger.warning(
                    "Equity: price fetch failed for %s (%s); using last known price %s",
                    symbol,
                    exc,
                    price,
                )
            if price is None:
                unpriced.append(symbol)
                price = 0.0
            holding_value = base_balance * price
            self.latest_holdings_value[symbol] = holding_value
            total_equity = total_equity + holding_value
        self.unpriced_symbols = unpriced
        return float(total_equity)

    def resting_buy_notional(self) -> Dict[str, float]:
        """Return {symbol: USD notional of resting buy orders} from the provider."""
        if self._resting_buy_provider is None:
            return {}
        return self._resting_buy_provider()

    def grid_capital(self) -> float:
        """Capital the grid sizes its orders from.

        Paper: paper_starting_equity (the simulated account).
        Live: real mark-to-market account equity x live.capital_allocation_pct,
        never more than live.max_notional_usd.

        Returns:
            Grid capital in USD.
        """
        if self.config.mode != "live":
            return float(self.config.paper_starting_equity)
        allocated = self.latest_equity * self.config.live.capital_allocation_pct
        cap = self.config.live.max_notional_usd
        if allocated > cap:
            return float(cap)
        return float(allocated)

    # -----------------------------------------------------------------------
    # Periodic refresh / day rollover
    # -----------------------------------------------------------------------

    async def refresh(self) -> None:
        """Recompute equity, handle UTC rollover, update peak, check the drawdown halt.

        Also upserts today's mark-to-market daily equity snapshot.
        """
        try:
            current_equity = self.compute_equity()
        except Exception as exc:
            logger.error("Risk guard: equity refresh failed: %s", exc)
            return
        self.latest_equity = current_equity

        today = self._now_fn().date()
        if today != self.current_day:
            self._record_snapshot(self.current_day, current_equity)
            logger.info(
                "UTC day rollover %s -> %s: resetting daily counters (grid buys today=%d)",
                self.current_day.isoformat(),
                today.isoformat(),
                self.risk_manager.grid_buys_today,
            )
            self.risk_manager.reset_for_new_day(current_equity)
            self.daily_cap_reached = False
            self.current_day = today

        self.risk_manager.update_peak_equity(current_equity)
        if not self.halted:
            should_halt, reason = self.risk_manager.check_total_drawdown_halt(current_equity)
            if should_halt:
                self.halted = True
                self.halt_reason = reason
                logger.error("TOTAL DRAWDOWN HALT — new buys stopped: %s", reason)
                await self.notifier.notify_circuit_breaker(
                    f"{reason}. All new grid/DCA buys are halted and resting grid buys "
                    "are being cancelled. Sells continue. Restart the bot to clear."
                )

        self._record_snapshot(today, current_equity)

    def _record_snapshot(self, snapshot_date: date, ending_equity: float) -> None:
        """Upsert one mark-to-market daily equity row.

        Args:
            snapshot_date: UTC date of the row.
            ending_equity: Mark-to-market equity at the time of the snapshot.
        """
        try:
            self.ledger.record_daily_equity(
                equity_date=snapshot_date,
                mode=self.config.mode,
                starting_equity=self.risk_manager.starting_equity_today,
                ending_equity=ending_equity,
                realized_pnl=self.risk_manager.realized_pnl_today,
                trade_count=self.risk_manager.trades_today,
            )
        except Exception as exc:
            logger.error("Failed to record daily equity snapshot: %s", exc)

    def record_final_snapshot(self) -> None:
        """Write today's snapshot on shutdown using a fresh equity reading."""
        try:
            self.latest_equity = self.compute_equity()
        except Exception as exc:
            logger.error("Final equity reading failed, using last value: %s", exc)
        self._record_snapshot(self.current_day, self.latest_equity)

    # -----------------------------------------------------------------------
    # Buy gate
    # -----------------------------------------------------------------------

    def buys_blocked(self) -> Tuple[bool, str]:
        """Return (blocked, reason) for conditions that stop ALL new grid buys."""
        if self.halted:
            return True, self.halt_reason
        can_buy, reason = self.risk_manager.can_grid_buy()
        if not can_buy:
            return True, reason
        return False, "ok"

    def check_buy(
        self,
        symbol: str,
        order_notional: float,
        is_grid: bool = True,
    ) -> Tuple[bool, str]:
        """Decide whether a new buy order may be placed.

        Args:
            symbol: Trading pair being bought.
            order_notional: USD value of the new order.
            is_grid: True for grid buys (daily cap and per-ticker cap apply);
                False for DCA (drawdown halt and live notional cap apply).

        Returns:
            Tuple of (allowed, reason).
        """
        if self.halted:
            return False, self.halt_reason

        if is_grid:
            can_buy, reason = self.risk_manager.can_grid_buy()
            if not can_buy:
                return False, reason

        resting = self.resting_buy_notional()
        if is_grid:
            symbol_holding = self.latest_holdings_value.get(symbol, 0.0)
            symbol_resting = resting.get(symbol, 0.0)
            ticker_exposure = symbol_holding + symbol_resting + order_notional
            under_cap, cap_reason = self.risk_manager.check_per_ticker_exposure(
                ticker_position_value=ticker_exposure,
                sub_strategy_allocation=self.grid_capital(),
            )
            if not under_cap:
                return False, cap_reason

        if self.config.mode == "live":
            if len(self.unpriced_symbols) > 0:
                reason = (
                    "Live notional cap cannot be verified: no price for held "
                    f"{', '.join(self.unpriced_symbols)}"
                )
                return False, reason
            total_holdings = 0.0
            for value in self.latest_holdings_value.values():
                total_holdings = total_holdings + value
            total_resting = 0.0
            for value in resting.values():
                total_resting = total_resting + value
            deployed_after = total_holdings + total_resting + order_notional
            max_notional = self.config.live.max_notional_usd
            if deployed_after > max_notional:
                reason = (
                    f"Live notional cap: deployed would be {deployed_after:.2f} "
                    f"(holdings {total_holdings:.2f} + resting buys {total_resting:.2f} "
                    f"+ order {order_notional:.2f}) > live.max_notional_usd {max_notional:.2f}"
                )
                return False, reason

        return True, "risk checks passed"

    def record_grid_buy_fill(self) -> None:
        """Count one grid buy fill toward today's cap."""
        self.risk_manager.record_grid_buy()
        can_buy, reason = self.risk_manager.can_grid_buy()
        if not can_buy and not self.daily_cap_reached:
            self.daily_cap_reached = True
            logger.warning("Daily grid buy cap reached: %s", reason)

    def record_cycle_pnl(self, pnl: float) -> None:
        """Count a completed cycle's realized PnL toward today's totals."""
        self.risk_manager.record_realized_pnl(pnl)

    async def run(self) -> None:
        """Refresh periodically until cancelled."""
        while True:
            await asyncio.sleep(_REFRESH_INTERVAL_SECONDS)
            await self.refresh()


def _utc_now() -> datetime:
    """Return the current UTC time."""
    return datetime.now(tz=timezone.utc)
