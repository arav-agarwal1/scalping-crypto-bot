"""Tests for src/paper_exchange.py."""

from src.config import Config
from src.paper_exchange import PaperExchange


def _make_config(**overrides) -> Config:
    """Create a Config with test-friendly defaults."""
    defaults = dict(
        mode="paper",
        coinbase_api_key_name="",
        coinbase_private_key="",
        anthropic_api_key="test-key",
        discord_webhook_url="https://discord.com/api/webhooks/test",
        symbols=["BTC-USD"],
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
    defaults.update(overrides)
    return Config(**defaults)


class TestLimitBuy:
    """Tests for limit buy order placement and fill logic."""

    def test_limit_buy_below_market_does_not_fill(self):
        """A limit buy priced below the current market should not fill on a high-price tick."""
        config = _make_config()
        exchange = PaperExchange(config)
        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=49000.0)
        filled_ids = exchange.process_tick("BTC-USD", latest_price=50000.0)
        assert order_id not in filled_ids
        order = exchange.get_order(order_id)
        assert order["status"] == "open"

    def test_limit_buy_fills_when_price_drops_to_limit(self):
        """A limit buy fills when the market price falls to or below the limit price."""
        config = _make_config()
        exchange = PaperExchange(config)
        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=50000.0)
        filled_ids = exchange.process_tick("BTC-USD", latest_price=50000.0)
        assert order_id in filled_ids
        order = exchange.get_order(order_id)
        assert order["status"] == "filled"
        assert order["filled_size"] == 0.01
        assert order["average_filled_price"] == 50000.0

    def test_limit_buy_above_market_fills_immediately(self):
        """A limit buy priced above the market fills on the very next tick."""
        config = _make_config()
        exchange = PaperExchange(config)
        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=51000.0)
        filled_ids = exchange.process_tick("BTC-USD", latest_price=50000.0)
        assert order_id in filled_ids


class TestFeeDeduction:
    """Tests that fees are correctly deducted from balances."""

    def test_maker_fee_deducted_on_limit_buy_fill(self):
        """After a limit buy fills, USD balance should be reduced by cost plus maker fee."""
        config = _make_config(paper_maker_fee_pct=0.004, paper_starting_equity=10000.0)
        exchange = PaperExchange(config)
        initial_usd = exchange.get_balance("USD")

        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=50000.0)
        exchange.process_tick("BTC-USD", latest_price=50000.0)

        cost = 50000.0 * 0.01
        fee = cost * 0.004
        expected_usd = initial_usd - cost - fee
        remaining_usd = exchange.get_balance("USD")
        assert abs(remaining_usd - expected_usd) < 0.0001, (
            f"Expected USD={expected_usd:.4f}, got {remaining_usd:.4f}"
        )

    def test_base_currency_credited_on_limit_buy_fill(self):
        """After a limit buy fills, base currency balance should increase by base_size."""
        config = _make_config()
        exchange = PaperExchange(config)
        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=50000.0)
        exchange.process_tick("BTC-USD", latest_price=50000.0)
        btc_balance = exchange.get_balance("BTC")
        assert abs(btc_balance - 0.01) < 0.000001


class TestStopLoss:
    """Tests for stop-limit sell order behavior."""

    def test_stop_loss_does_not_trigger_above_stop_price(self):
        """A stop-limit sell should not trigger if price stays above stop_price."""
        config = _make_config()
        exchange = PaperExchange(config)
        exchange.balance["BTC"] = 0.01
        exchange.balance["USD"] = 0.0

        order_id = exchange.place_stop_limit_sell(
            "BTC-USD", base_size=0.01, stop_price=48000.0, limit_price=47952.0
        )
        filled_ids = exchange.process_tick("BTC-USD", latest_price=50000.0)
        assert order_id not in filled_ids

    def test_stop_loss_triggers_on_price_drop(self):
        """A stop-limit sell fills when price drops to stop_price."""
        config = _make_config()
        exchange = PaperExchange(config)
        exchange.balance["BTC"] = 0.01
        exchange.balance["USD"] = 0.0

        order_id = exchange.place_stop_limit_sell(
            "BTC-USD", base_size=0.01, stop_price=48000.0, limit_price=47952.0
        )
        filled_ids = exchange.process_tick("BTC-USD", latest_price=48000.0)
        assert order_id in filled_ids
        order = exchange.get_order(order_id)
        assert order["status"] == "filled"

    def test_stop_loss_fills_with_slippage_on_gap_down(self):
        """When price gaps below limit_price, fill at slippage price (limit * 0.998)."""
        config = _make_config()
        exchange = PaperExchange(config)
        exchange.balance["BTC"] = 0.01
        exchange.balance["USD"] = 0.0

        stop_price = 48000.0
        limit_price = 47952.0
        order_id = exchange.place_stop_limit_sell(
            "BTC-USD", base_size=0.01, stop_price=stop_price, limit_price=limit_price
        )
        gap_price = 47000.0
        filled_ids = exchange.process_tick("BTC-USD", latest_price=gap_price)
        assert order_id in filled_ids

        order = exchange.get_order(order_id)
        fill_price = order["average_filled_price"]
        slippage_price = limit_price * 0.998
        expected_fill = min(slippage_price, gap_price)
        assert abs(fill_price - expected_fill) < 0.01, (
            f"Expected fill at {expected_fill:.2f}, got {fill_price:.2f}"
        )

    def test_taker_fee_deducted_on_stop_fill(self):
        """Taker fee is applied on stop-limit fills."""
        config = _make_config(paper_taker_fee_pct=0.006)
        exchange = PaperExchange(config)
        exchange.balance["BTC"] = 0.01
        exchange.balance["USD"] = 0.0

        order_id = exchange.place_stop_limit_sell(
            "BTC-USD", base_size=0.01, stop_price=48000.0, limit_price=47952.0
        )
        exchange.process_tick("BTC-USD", latest_price=48000.0)
        order = exchange.get_order(order_id)

        fill_price = order["average_filled_price"]
        expected_fee = fill_price * 0.01 * 0.006
        assert abs(order["fee"] - expected_fee) < 0.0001, (
            f"Expected fee {expected_fee:.6f}, got {order['fee']:.6f}"
        )


class TestCancelOrder:
    """Tests for order cancellation."""

    def test_cancel_removes_order_from_open_orders(self):
        """Cancelling an order should remove it from open_orders."""
        config = _make_config()
        exchange = PaperExchange(config)
        order_id = exchange.place_limit_buy("BTC-USD", base_size=0.01, limit_price=45000.0)
        result = exchange.cancel_order(order_id)
        assert result is True
        filled_ids = exchange.process_tick("BTC-USD", latest_price=44000.0)
        assert order_id not in filled_ids

    def test_cancel_nonexistent_order_returns_false(self):
        """Cancelling an order ID that doesn't exist should return False."""
        config = _make_config()
        exchange = PaperExchange(config)
        result = exchange.cancel_order("PAPER-nonexistent")
        assert result is False
