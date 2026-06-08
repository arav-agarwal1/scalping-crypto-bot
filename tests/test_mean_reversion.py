"""Tests for the mean-reversion signal in src/signals.py."""

from src.config import MeanReversionConfig
from src.regime_detector import MarketRegime
from src.signals import _bollinger_bands
from src.signals import generate_mean_reversion_signal


def _cfg() -> MeanReversionConfig:
    """Return a default mean-reversion config (rsi<30, bb 20/2, 1.5*ATR, 10-bar stop)."""
    return MeanReversionConfig()


class TestEntry:
    """Entry-side behaviour (position is None)."""

    def test_buys_when_all_conditions_met(self):
        """RANGE + close below lower band + RSI oversold → buy at the lower band."""
        closes = [100.0] * 19 + [90.0]
        lower_band, _middle, _upper = _bollinger_bands(closes, 20, 2.0)
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=25.0,
            atr_value=2.0,
            position=None,
            cfg=_cfg(),
        )
        assert signal.action == "buy"
        assert abs(signal.limit_price - lower_band) < 1e-9

    def test_holds_when_regime_not_range(self):
        """A TREND regime blocks entry even when price/RSI qualify."""
        closes = [100.0] * 19 + [90.0]
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.TREND,
            closes=closes,
            rsi_value=25.0,
            atr_value=2.0,
            position=None,
            cfg=_cfg(),
        )
        assert signal.action == "hold"
        assert "regime!=RANGE" in signal.reason

    def test_holds_when_rsi_not_oversold(self):
        """RSI at/above the threshold blocks entry."""
        closes = [100.0] * 19 + [90.0]
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=50.0,
            atr_value=2.0,
            position=None,
            cfg=_cfg(),
        )
        assert signal.action == "hold"
        assert "rsi>=threshold" in signal.reason

    def test_holds_when_not_below_lower_band(self):
        """Price at the mean (flat series) is not below the band → hold."""
        closes = [100.0] * 20
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=25.0,
            atr_value=2.0,
            position=None,
            cfg=_cfg(),
        )
        assert signal.action == "hold"


class TestExit:
    """Exit-side behaviour (position is open)."""

    def test_sells_at_middle_band(self):
        """Reverting to the middle band closes the position at the middle band."""
        closes = [100.0] * 19 + [101.0]
        _lower, middle_band, _upper = _bollinger_bands(closes, 20, 2.0)
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=55.0,
            atr_value=2.0,
            position={"entry_price": 90.0, "bars_held": 2},
            cfg=_cfg(),
        )
        assert signal.action == "sell"
        assert "middle band" in signal.reason
        assert abs(signal.limit_price - middle_band) < 1e-9

    def test_sells_on_atr_stop(self):
        """Price hitting the ATR stop closes the position at the stop price."""
        closes = [100.0] * 19 + [92.0]
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=40.0,
            atr_value=5.0,
            position={"entry_price": 100.0, "bars_held": 2},
            cfg=_cfg(),
        )
        # ATR stop = 100 - 1.5*5 = 92.5; latest 92 <= 92.5, middle ~99.6 not reached.
        assert signal.action == "sell"
        assert "ATR stop" in signal.reason
        assert abs(signal.limit_price - 92.5) < 1e-9

    def test_sells_on_time_stop(self):
        """Holding past time_stop_bars without reverting closes at the latest price."""
        closes = [100.0] * 19 + [98.0]
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=45.0,
            atr_value=2.0,
            position={"entry_price": 100.0, "bars_held": 10},
            cfg=_cfg(),
        )
        # middle ~99.9 not reached; ATR stop = 97, latest 98 > 97; bars_held 10 >= 10.
        assert signal.action == "sell"
        assert "time stop" in signal.reason
        assert abs(signal.limit_price - 98.0) < 1e-9

    def test_holds_when_no_exit_trigger(self):
        """No exit trigger keeps the position open."""
        closes = [100.0] * 19 + [98.0]
        signal = generate_mean_reversion_signal(
            regime=MarketRegime.RANGE,
            closes=closes,
            rsi_value=45.0,
            atr_value=2.0,
            position={"entry_price": 100.0, "bars_held": 2},
            cfg=_cfg(),
        )
        assert signal.action == "hold"
