"""Loads environment variables and config.yaml into a Config dataclass."""

import logging
import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Grid keys that older config.yaml files carried but no code ever implemented.
# They are ignored (with a warning) so a stale config cannot imply a stop-loss
# that does not exist.
_REMOVED_GRID_KEYS = ["stop_loss_pct", "trailing_activation_pct", "trailing_distance_pct"]


@dataclass
class DCAConfig:
    """Configuration for the DCA sub-strategy."""

    enabled: bool
    symbol: str
    allocation_pct: float
    interval_hours: int
    dollar_amount: float
    sentiment_pause_threshold: float
    sentiment_lookback_minutes: int
    resume_after_clear_hours: int


@dataclass
class SymbolAllocationConfig:
    """Per-symbol capital allocation for the multi-symbol grid."""

    symbol: str
    allocation_pct: float


@dataclass
class GridConfig:
    """Configuration for the Grid sub-strategy.

    symbols: ordered list of (symbol, allocation_pct) pairs that must sum to 1.0.
    Allocation validation is enforced at load time in _parse_strategy_config.
    """

    enabled: bool
    symbols: List[SymbolAllocationConfig]
    levels: int
    spacing_pct: float
    bb_period_days: int
    bb_std: float
    recalibration_hour_utc: int
    sentiment_pause_threshold: float
    sentiment_lookback_minutes: int
    resume_after_clear_hours: int
    # Extension halt: pause buys when price drops > |threshold| band-widths below lower BB.
    # Ratio = (current_price - bb_lower) / band_width; halt when ratio < threshold (e.g. < -1.0).
    extension_halt_threshold: float = -1.0
    extension_resume_hours: int = 6


@dataclass
class StrategyRiskConfig:
    """Risk limits specific to the DCA+Grid strategy."""

    total_drawdown_halt_pct: float
    max_grid_buys_per_day: int
    per_ticker_exposure_cap_pct: float


@dataclass
class LiveConfig:
    """Hard limits that apply only when mode is 'live'.

    max_notional_usd: ceiling on total live capital the bot may have deployed
        (market value of held grid/DCA coins + resting buy orders + the new order).
        Checked before every live buy.  Grid sizing is also capped at this value.
    capital_allocation_pct: fraction of the real account equity (USD + held grid
        coins, marked to market) that grid sizing may use in live mode.
    """

    max_notional_usd: float = 100.0
    capital_allocation_pct: float = 1.0


def _default_live_config() -> LiveConfig:
    """Return the conservative default live limits."""
    return LiveConfig(max_notional_usd=100.0, capital_allocation_pct=1.0)


@dataclass
class StrategyConfig:
    """Top-level strategy configuration block."""

    mode: str
    dca: DCAConfig
    grid: GridConfig
    risk: StrategyRiskConfig


def _default_strategy_config() -> StrategyConfig:
    """Return a default StrategyConfig matching config.yaml defaults.

    Used as the field default_factory so tests that don't load config.yaml
    still get sensible values.
    """
    return StrategyConfig(
        mode="dca_grid",
        dca=DCAConfig(
            enabled=True,
            symbol="BTC-USD",
            allocation_pct=0.60,
            interval_hours=6,
            dollar_amount=25.0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
        ),
        grid=GridConfig(
            enabled=True,
            symbols=[
                SymbolAllocationConfig(symbol="SOL-USD", allocation_pct=0.30),
                SymbolAllocationConfig(symbol="AVAX-USD", allocation_pct=0.25),
                SymbolAllocationConfig(symbol="LINK-USD", allocation_pct=0.25),
                SymbolAllocationConfig(symbol="ETH-USD", allocation_pct=0.20),
            ],
            levels=20,
            spacing_pct=0.015,
            bb_period_days=20,
            bb_std=2.0,
            recalibration_hour_utc=0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
            extension_halt_threshold=-1.0,
            extension_resume_hours=6,
        ),
        risk=StrategyRiskConfig(
            total_drawdown_halt_pct=0.20,
            max_grid_buys_per_day=30,
            per_ticker_exposure_cap_pct=0.80,
        ),
    )


@dataclass
class Config:
    """All runtime configuration for the bot."""

    mode: str
    coinbase_api_key_name: str
    coinbase_private_key: str
    anthropic_api_key: str
    discord_webhook_url: str
    symbols: List[str]
    risk_per_trade: float
    take_profit_pct: float
    stop_loss_pct: float
    trailing_activation_pct: float
    daily_loss_circuit_breaker: float
    max_trades_per_day: int
    cooldown_after_loss_minutes: int
    paper_starting_equity: float
    paper_maker_fee_pct: float
    paper_taker_fee_pct: float
    # Fields with defaults so existing test helpers continue to compile
    ema_short_period: int = 21
    ema_long_period: int = 55
    rsi_period: int = 14
    volume_zscore_period: int = 20
    candle_granularity_seconds: int = 300
    orderbook_imbalance_threshold: float = 0.55
    orderbook_depth: int = 5
    strategy: StrategyConfig = field(default_factory=_default_strategy_config)
    live: LiveConfig = field(default_factory=_default_live_config)


def load_config(args=None) -> "Config":
    """Load configuration from .env and config.yaml.

    Args:
        args: Optional argparse namespace. If provided, --mode overrides MODE in .env.

    Returns:
        Populated Config dataclass.

    Raises:
        ValueError: If required secrets are missing for the selected mode.
    """
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)

    yaml_path = Path(__file__).parent.parent / "config.yaml"
    with open(yaml_path, "r") as yaml_file:
        yaml_data = yaml.safe_load(yaml_file)

    mode = os.getenv("MODE", "paper")
    if args is not None and hasattr(args, "mode") and args.mode is not None:
        mode = args.mode

    coinbase_api_key_name = os.getenv("COINBASE_API_KEY_NAME", "")
    coinbase_private_key = os.getenv("COINBASE_PRIVATE_KEY", "")
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")
    discord_webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "")

    _validate_secrets(mode, coinbase_api_key_name, coinbase_private_key, anthropic_api_key, discord_webhook_url)

    symbols = yaml_data.get("symbols", ["BTC-USD", "ETH-USD"])
    if args is not None and hasattr(args, "symbol") and args.symbol is not None:
        symbols = args.symbol.split(",")

    risk_per_trade = float(yaml_data.get("risk_per_trade", 0.005))
    take_profit_pct = float(yaml_data.get("take_profit_pct", 0.004))
    stop_loss_pct = float(yaml_data.get("stop_loss_pct", 0.0025))
    trailing_activation_pct = float(yaml_data.get("trailing_activation_pct", 0.002))
    daily_loss_circuit_breaker = float(yaml_data.get("daily_loss_circuit_breaker", 0.02))
    max_trades_per_day = int(yaml_data.get("max_trades_per_day", 20))
    cooldown_after_loss_minutes = int(yaml_data.get("cooldown_after_loss_minutes", 15))
    paper_starting_equity = float(yaml_data.get("paper_starting_equity", 10000.0))
    paper_maker_fee_pct = float(yaml_data.get("paper_maker_fee_pct", 0.004))
    paper_taker_fee_pct = float(yaml_data.get("paper_taker_fee_pct", 0.006))
    ema_short_period = int(yaml_data.get("ema_short_period", 21))
    ema_long_period = int(yaml_data.get("ema_long_period", 55))
    rsi_period = int(yaml_data.get("rsi_period", 14))
    volume_zscore_period = int(yaml_data.get("volume_zscore_period", 20))
    candle_granularity_seconds = int(yaml_data.get("candle_granularity_seconds", 300))
    orderbook_imbalance_threshold = float(yaml_data.get("orderbook_imbalance_threshold", 0.55))
    orderbook_depth = int(yaml_data.get("orderbook_depth", 5))

    strategy = _parse_strategy_config(yaml_data)
    live = _parse_live_config(yaml_data)

    config = Config(
        mode=mode,
        coinbase_api_key_name=coinbase_api_key_name,
        coinbase_private_key=coinbase_private_key,
        anthropic_api_key=anthropic_api_key,
        discord_webhook_url=discord_webhook_url,
        symbols=symbols,
        risk_per_trade=risk_per_trade,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
        trailing_activation_pct=trailing_activation_pct,
        daily_loss_circuit_breaker=daily_loss_circuit_breaker,
        max_trades_per_day=max_trades_per_day,
        cooldown_after_loss_minutes=cooldown_after_loss_minutes,
        paper_starting_equity=paper_starting_equity,
        paper_maker_fee_pct=paper_maker_fee_pct,
        paper_taker_fee_pct=paper_taker_fee_pct,
        ema_short_period=ema_short_period,
        ema_long_period=ema_long_period,
        rsi_period=rsi_period,
        volume_zscore_period=volume_zscore_period,
        candle_granularity_seconds=candle_granularity_seconds,
        orderbook_imbalance_threshold=orderbook_imbalance_threshold,
        orderbook_depth=orderbook_depth,
        strategy=strategy,
        live=live,
    )
    return config


def _parse_live_config(yaml_data: dict) -> LiveConfig:
    """Parse the optional top-level `live:` block of config.yaml.

    Args:
        yaml_data: Parsed config.yaml content.

    Returns:
        Populated LiveConfig.

    Raises:
        ValueError: If a limit is not a positive number / valid fraction.
    """
    live_data = yaml_data.get("live", {})
    if live_data is None:
        live_data = {}
    max_notional_usd = float(live_data.get("max_notional_usd", 100.0))
    capital_allocation_pct = float(live_data.get("capital_allocation_pct", 1.0))

    if max_notional_usd <= 0.0:
        raise ValueError(
            f"live.max_notional_usd must be > 0 (got {max_notional_usd}). Check config.yaml."
        )
    allocation_valid = capital_allocation_pct > 0.0 and capital_allocation_pct <= 1.0
    if not allocation_valid:
        raise ValueError(
            f"live.capital_allocation_pct must be in (0, 1] (got {capital_allocation_pct}). "
            "Check config.yaml."
        )
    return LiveConfig(
        max_notional_usd=max_notional_usd,
        capital_allocation_pct=capital_allocation_pct,
    )


def _parse_strategy_config(yaml_data: dict) -> StrategyConfig:
    """Parse the strategy section of config.yaml into a StrategyConfig.

    Falls back to defaults for any missing keys.

    Args:
        yaml_data: Parsed config.yaml content.

    Returns:
        Populated StrategyConfig.
    """
    strategy_data = yaml_data.get("strategy", {})
    strategy_mode = strategy_data.get("mode", "dca_grid")

    dca_data = strategy_data.get("dca", {})
    dca = DCAConfig(
        enabled=bool(dca_data.get("enabled", True)),
        symbol=str(dca_data.get("symbol", "BTC-USD")),
        allocation_pct=float(dca_data.get("allocation_pct", 0.60)),
        interval_hours=int(dca_data.get("interval_hours", 6)),
        dollar_amount=float(dca_data.get("dollar_amount", 25.0)),
        sentiment_pause_threshold=float(dca_data.get("sentiment_pause_threshold", -0.3)),
        sentiment_lookback_minutes=int(dca_data.get("sentiment_lookback_minutes", 60)),
        resume_after_clear_hours=int(dca_data.get("resume_after_clear_hours", 4)),
    )

    grid_data = strategy_data.get("grid", {})

    raw_symbols = grid_data.get("symbols", [])
    grid_symbols = []
    for entry in raw_symbols:
        grid_symbols.append(
            SymbolAllocationConfig(
                symbol=str(entry.get("symbol", "")),
                allocation_pct=float(entry.get("allocation_pct", 0.0)),
            )
        )

    if len(grid_symbols) > 0:
        total_alloc = sum(sc.allocation_pct for sc in grid_symbols)
        alloc_valid = abs(total_alloc - 1.0) <= 0.001
        if not alloc_valid:
            raise ValueError(
                f"Grid symbol allocations must sum to 1.0 "
                f"(got {total_alloc:.4f} across {len(grid_symbols)} symbols). "
                f"Check strategy.grid.symbols in config.yaml."
            )

    grid = GridConfig(
        enabled=bool(grid_data.get("enabled", True)),
        symbols=grid_symbols,
        levels=int(grid_data.get("levels", 20)),
        spacing_pct=float(grid_data.get("spacing_pct", 0.015)),
        bb_period_days=int(grid_data.get("bb_period_days", 20)),
        bb_std=float(grid_data.get("bb_std", 2.0)),
        recalibration_hour_utc=int(grid_data.get("recalibration_hour_utc", 0)),
        sentiment_pause_threshold=float(grid_data.get("sentiment_pause_threshold", -0.3)),
        sentiment_lookback_minutes=int(grid_data.get("sentiment_lookback_minutes", 60)),
        resume_after_clear_hours=int(grid_data.get("resume_after_clear_hours", 4)),
        extension_halt_threshold=float(grid_data.get("extension_halt_threshold", -1.0)),
        extension_resume_hours=int(grid_data.get("extension_resume_hours", 6)),
    )

    for removed_key in _REMOVED_GRID_KEYS:
        if removed_key in grid_data:
            logger.warning(
                "config.yaml strategy.grid.%s is not implemented by the grid strategy "
                "and is ignored. Remove it from config.yaml.",
                removed_key,
            )

    risk_data = strategy_data.get("risk", {})
    risk = StrategyRiskConfig(
        total_drawdown_halt_pct=float(risk_data.get("total_drawdown_halt_pct", 0.20)),
        max_grid_buys_per_day=int(risk_data.get("max_grid_buys_per_day", 30)),
        per_ticker_exposure_cap_pct=float(risk_data.get("per_ticker_exposure_cap_pct", 0.80)),
    )

    return StrategyConfig(mode=strategy_mode, dca=dca, grid=grid, risk=risk)


def _validate_secrets(
    mode: str,
    coinbase_api_key_name: str,
    coinbase_private_key: str,
    anthropic_api_key: str,
    discord_webhook_url: str,
) -> None:
    """Validate that required secrets are present for the given mode.

    Args:
        mode: One of 'backtest', 'paper', 'live'.
        coinbase_api_key_name: Coinbase API key name.
        coinbase_private_key: Coinbase EC private key.
        anthropic_api_key: Anthropic API key.
        discord_webhook_url: Discord webhook URL.

    Raises:
        ValueError: If any required secret for the mode is missing.
    """
    if mode == "live":
        missing_secrets = []
        if not coinbase_api_key_name:
            missing_secrets.append("COINBASE_API_KEY_NAME")
        if not coinbase_private_key:
            missing_secrets.append("COINBASE_PRIVATE_KEY")
        if not anthropic_api_key:
            missing_secrets.append("ANTHROPIC_API_KEY")
        if not discord_webhook_url:
            missing_secrets.append("DISCORD_WEBHOOK_URL")
        if missing_secrets:
            raise ValueError(
                f"Live mode requires all secrets. Missing: {', '.join(missing_secrets)}"
            )

    if mode == "paper":
        missing_secrets = []
        if not anthropic_api_key:
            missing_secrets.append("ANTHROPIC_API_KEY")
        if not discord_webhook_url:
            missing_secrets.append("DISCORD_WEBHOOK_URL")
        if missing_secrets:
            raise ValueError(
                f"Paper mode requires Anthropic key and Discord webhook. Missing: {', '.join(missing_secrets)}"
            )

    valid_modes = ["backtest", "paper", "live"]
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")
