"""Loads environment variables and config.yaml into a Config dataclass."""

import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv


@dataclass
class Config:
    """All runtime configuration for the scalping bot."""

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
    ema_short_period: int
    ema_long_period: int
    rsi_period: int
    volume_zscore_period: int
    candle_granularity_seconds: int
    orderbook_imbalance_threshold: float
    orderbook_depth: int


def load_config(args=None) -> Config:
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
    ema_short_period = int(yaml_data.get("ema_short_period", 9))
    ema_long_period = int(yaml_data.get("ema_long_period", 21))
    rsi_period = int(yaml_data.get("rsi_period", 14))
    volume_zscore_period = int(yaml_data.get("volume_zscore_period", 20))
    candle_granularity_seconds = int(yaml_data.get("candle_granularity_seconds", 60))
    orderbook_imbalance_threshold = float(yaml_data.get("orderbook_imbalance_threshold", 0.55))
    orderbook_depth = int(yaml_data.get("orderbook_depth", 5))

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
    )
    return config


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
