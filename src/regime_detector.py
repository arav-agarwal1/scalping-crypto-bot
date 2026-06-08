"""Composite market-regime classifier.

Combines three orthogonal views of the market into a single regime label:

- ADX (Wilder) measures trend strength — high ADX means a strong directional move.
- The Hurst exponent (rescaled-range estimate) measures persistence — H < 0.5 is
  mean-reverting, H > 0.5 is trending.
- Bollinger band width measures volatility expansion — narrow bands mean a squeeze.

TREND is driven by ADX alone (any strong directional move suspends new buys),
while RANGE is deliberately strict: it requires a quiet ADX, a mean-reverting
Hurst, AND squeezed bands all at once.  This asymmetry maximises drawdown
protection — the engine only accumulates when every signal agrees the market is
calm, and goes to cash at the first sign of a trend.

One detector instance tracks one symbol; the engine holds a separate instance per
symbol so persistence histories never mix.
"""

from enum import Enum
from typing import Dict
from typing import List

from src.config import RegimeConfig
from src.indicators import calculate_adx
from src.indicators import calculate_bollinger_band_width
from src.indicators import calculate_hurst_exponent


class MarketRegime(Enum):
    """The three market regimes the engine distinguishes.

    RANGE: calm, mean-reverting — the only regime in which new buys are allowed.
    TREND: a strong directional move — new buys are suspended.
    UNCERTAIN: neither clearly ranging nor clearly trending — new buys suspended.
    """

    RANGE = "range"
    TREND = "trend"
    UNCERTAIN = "uncertain"


class RegimeDetector:
    """Classifies the market regime for a single symbol with persistence smoothing.

    `classify` produces an instantaneous proposal from the latest candles;
    `confirm_regime` only switches the active regime after `persistence_bars`
    consecutive identical proposals, which suppresses single-bar flip-flopping.
    """

    adx_range_threshold: float
    hurst_range_threshold: float
    bb_width_range_threshold: float
    persistence_bars: int
    adx_period: int
    hurst_window: int
    bb_width_period: int
    bb_width_std: float
    _proposal_history: List[MarketRegime]
    _active_regime: MarketRegime
    _last_metrics: Dict[str, float]

    def __init__(
        self,
        adx_range_threshold: float = 20.0,
        hurst_range_threshold: float = 0.45,
        bb_width_range_threshold: float = 0.08,
        persistence_bars: int = 3,
        adx_period: int = 14,
        hurst_window: int = 128,
        bb_width_period: int = 20,
        bb_width_std: float = 2.0,
    ) -> None:
        """Initialise a detector with explicit thresholds and indicator periods.

        Args:
            adx_range_threshold: ADX below this is "no strong trend".
            hurst_range_threshold: Hurst below this is "mean-reverting".
            bb_width_range_threshold: Band width below this is "squeezed".
            persistence_bars: Consecutive identical proposals required to switch.
            adx_period: Wilder ADX window.
            hurst_window: Number of bars for the R/S Hurst estimate.
            bb_width_period: Bollinger band-width window.
            bb_width_std: Standard-deviation multiple for the band width.
        """
        self.adx_range_threshold = adx_range_threshold
        self.hurst_range_threshold = hurst_range_threshold
        self.bb_width_range_threshold = bb_width_range_threshold
        self.persistence_bars = persistence_bars
        self.adx_period = adx_period
        self.hurst_window = hurst_window
        self.bb_width_period = bb_width_period
        self.bb_width_std = bb_width_std
        self._proposal_history = []
        self._active_regime = MarketRegime.UNCERTAIN
        self._last_metrics = {"adx": 0.0, "hurst": 0.5, "bb_width": 0.0}

    @classmethod
    def from_config(cls, regime_config: RegimeConfig) -> "RegimeDetector":
        """Build a detector from a RegimeConfig dataclass.

        Args:
            regime_config: Parsed strategy.regime configuration.

        Returns:
            A RegimeDetector initialised with the config's thresholds and periods.
        """
        return cls(
            adx_range_threshold=regime_config.adx_range_threshold,
            hurst_range_threshold=regime_config.hurst_range_threshold,
            bb_width_range_threshold=regime_config.bb_width_range_threshold,
            persistence_bars=regime_config.persistence_bars,
            adx_period=regime_config.adx_period,
            hurst_window=regime_config.hurst_window,
            bb_width_period=regime_config.bb_width_period,
            bb_width_std=regime_config.bb_width_std,
        )

    def classify(
        self,
        highs: List[float],
        lows: List[float],
        closes: List[float],
    ) -> MarketRegime:
        """Produce an instantaneous regime proposal from the latest candles.

        Computes ADX, Hurst, and Bollinger band width, then returns RANGE only
        when all three agree the market is calm, TREND when ADX shows a strong
        move, and UNCERTAIN otherwise.  Does not apply persistence — use
        confirm_regime for the smoothed active regime.

        Args:
            highs: Bar high prices, oldest to newest.
            lows: Bar low prices, oldest to newest.
            closes: Bar close prices, oldest to newest.

        Returns:
            The proposed MarketRegime for this bar.
        """
        enough_bars = len(closes) >= self.bb_width_period
        if not enough_bars:
            return MarketRegime.UNCERTAIN

        adx_value = calculate_adx(highs, lows, closes, period=self.adx_period)
        hurst_value = calculate_hurst_exponent(closes, window=self.hurst_window)
        bb_width_value = calculate_bollinger_band_width(
            closes, period=self.bb_width_period, num_std=self.bb_width_std
        )
        self._last_metrics = {
            "adx": adx_value,
            "hurst": hurst_value,
            "bb_width": bb_width_value,
        }

        adx_is_low = adx_value < self.adx_range_threshold
        hurst_is_mean_reverting = hurst_value < self.hurst_range_threshold
        bands_are_squeezed = bb_width_value < self.bb_width_range_threshold
        is_ranging = adx_is_low and hurst_is_mean_reverting and bands_are_squeezed

        is_trending = adx_value >= self.adx_range_threshold

        if is_ranging:
            return MarketRegime.RANGE
        if is_trending:
            return MarketRegime.TREND
        return MarketRegime.UNCERTAIN

    def confirm_regime(self, proposed: MarketRegime) -> MarketRegime:
        """Switch the active regime only after enough consecutive agreement.

        Appends the proposal to a bounded history of length persistence_bars.
        The active regime updates to `proposed` only when the entire history is
        full and unanimous; otherwise the previous active regime is retained.

        Args:
            proposed: The latest proposal from classify().

        Returns:
            The smoothed active MarketRegime.
        """
        self._proposal_history.append(proposed)
        history_overflowed = len(self._proposal_history) > self.persistence_bars
        if history_overflowed:
            self._proposal_history = self._proposal_history[-self.persistence_bars:]

        has_full_history = len(self._proposal_history) >= self.persistence_bars
        all_agree = has_full_history and all(
            regime == proposed for regime in self._proposal_history
        )
        if all_agree:
            self._active_regime = proposed
        return self._active_regime

    @property
    def active_regime(self) -> MarketRegime:
        """Return the current smoothed active regime."""
        return self._active_regime

    @property
    def last_metrics(self) -> Dict[str, float]:
        """Return the ADX/Hurst/band-width values from the most recent classify call."""
        return dict(self._last_metrics)
