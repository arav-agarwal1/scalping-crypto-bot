"""Tests for src/regime_detector.py."""

import numpy as np

from src.regime_detector import MarketRegime
from src.regime_detector import RegimeDetector


def _trend_bars(n: int, start: float, step: float):
    """Build (highs, lows, closes) for a steady downtrend."""
    closes = []
    highs = []
    lows = []
    for i in range(n):
        close = start - step * i
        closes.append(close)
        highs.append(close + 0.2)
        lows.append(close - 0.2)
    return highs, lows, closes


def _calm_range_bars(n: int, level: float, noise: float, seed: int):
    """Build (highs, lows, closes) for a calm, mean-reverting range."""
    rng = np.random.default_rng(seed)
    closes = []
    highs = []
    lows = []
    previous_shock = 0.0
    for _ in range(n):
        # Negatively autocorrelated noise → mean-reverting (Hurst < 0.5).
        shock = -0.5 * previous_shock + rng.normal(0.0, noise)
        previous_shock = shock
        close = level + shock
        closes.append(close)
        highs.append(close + 0.05)
        lows.append(close - 0.05)
    return highs, lows, closes


class TestClassify:
    """Tests for RegimeDetector.classify()."""

    def test_downtrend_classifies_as_trend(self):
        """A steady downtrend has high ADX and must classify as TREND."""
        detector = RegimeDetector()
        highs, lows, closes = _trend_bars(120, 2003.0, 3.5)
        regime = detector.classify(highs, lows, closes)
        assert regime == MarketRegime.TREND, f"Expected TREND, got {regime}"

    def test_calm_range_classifies_as_range(self):
        """A calm, squeezed, mean-reverting market classifies as RANGE."""
        detector = RegimeDetector()
        highs, lows, closes = _calm_range_bars(200, 2000.0, 4.0, seed=3)
        regime = detector.classify(highs, lows, closes)
        assert regime == MarketRegime.RANGE, (
            f"Expected RANGE, got {regime} (metrics={detector.last_metrics})"
        )

    def test_insufficient_data_is_uncertain(self):
        """Too few bars to compute band width returns UNCERTAIN."""
        detector = RegimeDetector()
        highs, lows, closes = _trend_bars(5, 100.0, 1.0)
        regime = detector.classify(highs, lows, closes)
        assert regime == MarketRegime.UNCERTAIN

    def test_wide_bands_block_range_even_when_quiet(self):
        """A high band-width threshold violation keeps a market out of RANGE."""
        detector = RegimeDetector(bb_width_range_threshold=0.0)
        highs, lows, closes = _calm_range_bars(200, 2000.0, 4.0, seed=3)
        regime = detector.classify(highs, lows, closes)
        assert regime != MarketRegime.RANGE


class TestConfirmRegime:
    """Tests for RegimeDetector.confirm_regime() persistence."""

    def test_switches_only_after_persistence_bars(self):
        """The active regime flips only after persistence_bars identical proposals."""
        detector = RegimeDetector(persistence_bars=3)
        assert detector.active_regime == MarketRegime.UNCERTAIN

        first = detector.confirm_regime(MarketRegime.RANGE)
        assert first == MarketRegime.UNCERTAIN, "Should not switch on the first proposal"

        second = detector.confirm_regime(MarketRegime.RANGE)
        assert second == MarketRegime.UNCERTAIN, "Should not switch on the second proposal"

        third = detector.confirm_regime(MarketRegime.RANGE)
        assert third == MarketRegime.RANGE, "Should switch on the third identical proposal"

    def test_broken_streak_resets_persistence(self):
        """A differing proposal mid-streak prevents the switch."""
        detector = RegimeDetector(persistence_bars=3)
        detector.confirm_regime(MarketRegime.RANGE)
        detector.confirm_regime(MarketRegime.RANGE)
        interrupted = detector.confirm_regime(MarketRegime.TREND)
        assert interrupted == MarketRegime.UNCERTAIN, "A broken streak must not switch"

        # Now build a fresh unanimous streak of TREND.
        detector.confirm_regime(MarketRegime.TREND)
        confirmed = detector.confirm_regime(MarketRegime.TREND)
        assert confirmed == MarketRegime.TREND

    def test_active_regime_holds_until_new_unanimous_streak(self):
        """Once active, the regime holds through non-unanimous proposals."""
        detector = RegimeDetector(persistence_bars=2)
        detector.confirm_regime(MarketRegime.RANGE)
        active = detector.confirm_regime(MarketRegime.RANGE)
        assert active == MarketRegime.RANGE

        held = detector.confirm_regime(MarketRegime.TREND)
        assert held == MarketRegime.RANGE, "Single TREND proposal must not flip the regime"
