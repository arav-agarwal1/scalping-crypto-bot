"""Loads environment variables and config.yaml into a Config dataclass."""

import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv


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
    stop_loss_pct: float = 0.020
    trailing_activation_pct: float = 0.010
    trailing_distance_pct: float = 0.007


@dataclass
class StrategyRiskConfig:
    """Risk limits specific to the DCA+Grid strategy."""

    total_drawdown_halt_pct: float
    max_grid_buys_per_day: int
    per_ticker_exposure_cap_pct: float


@dataclass
class RegimeConfig:
    """Thresholds for the composite market-regime classifier.

    The regime is RANGE only when ADX, the Hurst exponent, and the Bollinger
    band width all sit below their range thresholds; TREND when ADX and Hurst
    are both elevated; otherwise UNCERTAIN.  All values are exposed here so the
    detector never hard-codes them.
    """

    adx_range_threshold: float = 20.0
    hurst_range_threshold: float = 0.45
    bb_width_range_threshold: float = 0.08
    persistence_bars: int = 3
    adx_period: int = 14
    hurst_window: int = 128
    bb_width_period: int = 20
    bb_width_std: float = 2.0
    regime_lookback_days: int = 60


@dataclass
class MeanReversionConfig:
    """Parameters for the discrete mean-reversion entry/exit engine.

    Entries fire only in a confirmed RANGE regime when price is below the lower
    Bollinger band and RSI is oversold.  Exits trigger on a return to the middle
    band, an ATR-based hard stop, or a bar-count time stop.
    """

    rsi_entry_threshold: float = 30.0
    rsi_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    atr_stop_multiplier: float = 1.5
    time_stop_bars: int = 10
    entry_granularity_seconds: int = 3600
    candle_lookback: int = 200
    max_concurrent_positions: int = 2
    max_entries_per_symbol: int = 2


@dataclass
class PortfolioRiskConfig:
    """Portfolio-level risk overlay: quarter-Kelly sizing and a circuit breaker.

    Kelly inputs (win rate, reward/risk) are seeded from config and blended
    toward rolling realised statistics as closed trades accumulate.  The circuit
    breaker halts new entries when equity falls to circuit_breaker_pct of the
    rolling peak, then enforces a cooldown.
    """

    kelly_multiplier: float = 0.25
    kelly_cap: float = 0.05
    seed_win_rate: float = 0.5
    seed_reward_risk: float = 1.5
    kelly_full_weight_trades: int = 30
    circuit_breaker_pct: float = 0.95
    cooldown_hours: int = 12


@dataclass
class StrategyConfig:
    """Top-level strategy configuration block."""

    mode: str
    dca: DCAConfig
    grid: GridConfig
    risk: StrategyRiskConfig
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    mean_reversion: MeanReversionConfig = field(default_factory=MeanReversionConfig)
    portfolio_risk: PortfolioRiskConfig = field(default_factory=PortfolioRiskConfig)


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
            stop_loss_pct=0.020,
            trailing_activation_pct=0.010,
            trailing_distance_pct=0.007,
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
    )
    return config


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
        stop_loss_pct=float(grid_data.get("stop_loss_pct", 0.020)),
        trailing_activation_pct=float(grid_data.get("trailing_activation_pct", 0.010)),
        trailing_distance_pct=float(grid_data.get("trailing_distance_pct", 0.007)),
    )

    risk_data = strategy_data.get("risk", {})
    risk = StrategyRiskConfig(
        total_drawdown_halt_pct=float(risk_data.get("total_drawdown_halt_pct", 0.20)),
        max_grid_buys_per_day=int(risk_data.get("max_grid_buys_per_day", 30)),
        per_ticker_exposure_cap_pct=float(risk_data.get("per_ticker_exposure_cap_pct", 0.80)),
    )

    regime = _parse_regime_config(strategy_data.get("regime", {}))
    mean_reversion = _parse_mean_reversion_config(strategy_data.get("mean_reversion", {}))
    portfolio_risk = _parse_portfolio_risk_config(strategy_data.get("portfolio", {}))

    return StrategyConfig(
        mode=strategy_mode,
        dca=dca,
        grid=grid,
        risk=risk,
        regime=regime,
        mean_reversion=mean_reversion,
        portfolio_risk=portfolio_risk,
    )


def _parse_regime_config(regime_data: dict) -> RegimeConfig:
    """Parse the strategy.regime block into a RegimeConfig.

    Args:
        regime_data: The 'regime' sub-dict of the strategy config, possibly empty.

    Returns:
        Populated RegimeConfig with defaults for any missing keys.
    """
    return RegimeConfig(
        adx_range_threshold=float(regime_data.get("adx_range_threshold", 20.0)),
        hurst_range_threshold=float(regime_data.get("hurst_range_threshold", 0.45)),
        bb_width_range_threshold=float(regime_data.get("bb_width_range_threshold", 0.08)),
        persistence_bars=int(regime_data.get("persistence_bars", 3)),
        adx_period=int(regime_data.get("adx_period", 14)),
        hurst_window=int(regime_data.get("hurst_window", 128)),
        bb_width_period=int(regime_data.get("bb_width_period", 20)),
        bb_width_std=float(regime_data.get("bb_width_std", 2.0)),
        regime_lookback_days=int(regime_data.get("regime_lookback_days", 60)),
    )


def _parse_mean_reversion_config(mr_data: dict) -> MeanReversionConfig:
    """Parse the strategy.mean_reversion block into a MeanReversionConfig.

    Args:
        mr_data: The 'mean_reversion' sub-dict of the strategy config, possibly empty.

    Returns:
        Populated MeanReversionConfig with defaults for any missing keys.
    """
    return MeanReversionConfig(
        rsi_entry_threshold=float(mr_data.get("rsi_entry_threshold", 30.0)),
        rsi_period=int(mr_data.get("rsi_period", 14)),
        bb_period=int(mr_data.get("bb_period", 20)),
        bb_std=float(mr_data.get("bb_std", 2.0)),
        atr_period=int(mr_data.get("atr_period", 14)),
        atr_stop_multiplier=float(mr_data.get("atr_stop_multiplier", 1.5)),
        time_stop_bars=int(mr_data.get("time_stop_bars", 10)),
        entry_granularity_seconds=int(mr_data.get("entry_granularity_seconds", 3600)),
        candle_lookback=int(mr_data.get("candle_lookback", 200)),
        max_concurrent_positions=int(mr_data.get("max_concurrent_positions", 2)),
        max_entries_per_symbol=int(mr_data.get("max_entries_per_symbol", 2)),
    )


def _parse_portfolio_risk_config(portfolio_data: dict) -> PortfolioRiskConfig:
    """Parse the strategy.portfolio block into a PortfolioRiskConfig.

    Args:
        portfolio_data: The 'portfolio' sub-dict of the strategy config, possibly empty.

    Returns:
        Populated PortfolioRiskConfig with defaults for any missing keys.
    """
    return PortfolioRiskConfig(
        kelly_multiplier=float(portfolio_data.get("kelly_multiplier", 0.25)),
        kelly_cap=float(portfolio_data.get("kelly_cap", 0.05)),
        seed_win_rate=float(portfolio_data.get("seed_win_rate", 0.5)),
        seed_reward_risk=float(portfolio_data.get("seed_reward_risk", 1.5)),
        kelly_full_weight_trades=int(portfolio_data.get("kelly_full_weight_trades", 30)),
        circuit_breaker_pct=float(portfolio_data.get("circuit_breaker_pct", 0.95)),
        cooldown_hours=int(portfolio_data.get("cooldown_hours", 12)),
    )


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
