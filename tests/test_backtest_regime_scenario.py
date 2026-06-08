"""June 2-7 drawdown scenario: the regime gate must force the bot to cash.

Replays a synthetic downtrend matching the real June 2-7 move (ETH ~$2003→$1582,
SOL ~$82→$62) through the mean-reversion backtest and asserts that the regime
gate produces zero new buys and keeps portfolio drawdown well under 8%.  A calm
range control shows the gate is regime-sensitive — it opens (predominantly RANGE)
in a quiet market and stays shut (zero RANGE) in the downtrend — so the trend
assertion reflects the gate, not a universally dead engine.  The full
entry → fill → exit path is covered separately in tests/test_grid_strategy.py.
"""

from src.backtest import _simulate_regime_mr
from src.backtest import generate_range_candles
from src.backtest import generate_trend_candles
from src.config import Config
from src.config import DCAConfig
from src.config import GridConfig
from src.config import StrategyConfig
from src.config import StrategyRiskConfig
from src.config import SymbolAllocationConfig

_START_UNIX = 1717286400  # 2024-06-02 00:00 UTC


def _config(symbols) -> Config:
    """Build a paper Config whose mean-reversion universe is the given symbols."""
    allocation = 1.0 / len(symbols)
    config = Config(
        mode="backtest",
        coinbase_api_key_name="",
        coinbase_private_key="",
        anthropic_api_key="test-key",
        discord_webhook_url="https://discord.com/api/webhooks/test",
        symbols=list(symbols),
        risk_per_trade=0.005,
        take_profit_pct=0.004,
        stop_loss_pct=0.0025,
        trailing_activation_pct=0.002,
        daily_loss_circuit_breaker=0.02,
        max_trades_per_day=20,
        cooldown_after_loss_minutes=15,
        paper_starting_equity=10000.0,
        paper_maker_fee_pct=0.004,
        paper_taker_fee_pct=0.006,
    )
    config.strategy = StrategyConfig(
        mode="dca_grid",
        dca=DCAConfig(
            enabled=False,
            symbol="BTC-USD",
            allocation_pct=0.0,
            interval_hours=6,
            dollar_amount=25.0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
        ),
        grid=GridConfig(
            enabled=True,
            symbols=[SymbolAllocationConfig(symbol=s, allocation_pct=allocation) for s in symbols],
            levels=20,
            spacing_pct=0.015,
            bb_period_days=20,
            bb_std=2.0,
            recalibration_hour_utc=0,
            sentiment_pause_threshold=-0.3,
            sentiment_lookback_minutes=60,
            resume_after_clear_hours=4,
        ),
        risk=StrategyRiskConfig(
            total_drawdown_halt_pct=0.20,
            max_grid_buys_per_day=30,
            per_ticker_exposure_cap_pct=0.80,
        ),
    )
    return config


def test_downtrend_forces_cash_and_limits_drawdown():
    """The June 2-7 downtrend must produce zero buys and < 8% drawdown."""
    eth_candles = generate_trend_candles(2003.0, 1582.0, 130, _START_UNIX, seed=1)
    sol_candles = generate_trend_candles(82.0, 62.0, 130, _START_UNIX, seed=2)
    config = _config(["ETH-USD", "SOL-USD"])

    result = _simulate_regime_mr(config, {"ETH-USD": eth_candles, "SOL-USD": sol_candles})

    assert result["buys_placed"] == 0, (
        f"Regime gate failed — {result['buys_placed']} buys during the downtrend"
    )
    assert result["max_drawdown"] < 0.08, (
        f"Drawdown {result['max_drawdown'] * 100:.2f}% exceeded the 8% limit"
    )
    assert result["regime_counts"]["trend"] > 0, (
        "The downtrend was never classified TREND — assertion would be vacuous"
    )
    assert result["regime_counts"]["range"] == 0, (
        "The downtrend should never open the RANGE gate"
    )


def test_range_gate_opens_in_calm_market():
    """A calm market is predominantly RANGE, unlike the downtrend (gate is regime-sensitive)."""
    eth_candles = generate_range_candles(2000.0, 18.0, 400, _START_UNIX, seed=5)
    config = _config(["ETH-USD"])

    result = _simulate_regime_mr(config, {"ETH-USD": eth_candles})

    assert result["regime_counts"]["range"] > 0, "The gate never opened in a calm market"
    assert result["regime_counts"]["range"] > result["regime_counts"]["trend"], (
        "A calm market should be predominantly RANGE, not TREND"
    )
