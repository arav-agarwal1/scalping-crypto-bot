"""Grid range calibration using Bollinger Bands on historical daily candles."""

import logging
import math
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def compute_grid_range(
    symbol: str,
    exchange,
    days: int = 20,
    num_std: float = 2.0,
) -> Dict:
    """Compute the grid trading range using Bollinger Bands on daily candles.

    Fetches the last `days` daily candles via the exchange, then computes a
    simple mean ± (num_std * std) envelope.  If the resulting lower bound
    would be negative it is floored at zero.

    Args:
        symbol: Trading pair, e.g. 'ETH-USD'.
        exchange: Exchange instance with a get_daily_candles(symbol, days) method.
        days: Number of daily candles to use for the calculation.
        num_std: Number of standard deviations for the band width.

    Returns:
        Dict with keys: upper (float), lower (float), mid (float),
        computed_at (ISO timestamp string).
    """
    candles_df = exchange.get_daily_candles(symbol, days)
    return compute_grid_range_from_candles(candles_df, num_std)


def compute_grid_range_from_candles(
    candles_df: pd.DataFrame,
    num_std: float = 2.0,
) -> Dict:
    """Compute the grid range directly from a candles DataFrame.

    Accepts any DataFrame that has a 'close' column.  Useful for tests
    and for the backtest engine which already holds the candle data.

    Args:
        candles_df: DataFrame with at least a 'close' column of daily prices.
        num_std: Number of standard deviations for the Bollinger Band width.

    Returns:
        Dict with keys: upper (float), lower (float), mid (float),
        computed_at (ISO timestamp string).

    Raises:
        ValueError: If the DataFrame is empty.
    """
    if len(candles_df) == 0:
        raise ValueError("Cannot compute grid range from an empty candles DataFrame")

    closes = candles_df["close"].astype(float)
    mean_close = float(closes.mean())

    if len(closes) > 1:
        std_close = float(closes.std(ddof=1))
    else:
        std_close = 0.0

    upper = mean_close + num_std * std_close
    lower = mean_close - num_std * std_close

    lower_is_negative = lower < 0.0
    if lower_is_negative:
        lower = 0.0

    computed_at = datetime.now(tz=timezone.utc).isoformat()

    return {
        "upper": upper,
        "lower": lower,
        "mid": mean_close,
        "computed_at": computed_at,
    }


class RangeCalibrator:
    """Manages recurring grid range calibration.

    Wraps compute_grid_range and remembers the last computed range so
    the GridStrategy can check whether a recalibration is needed.
    """

    def __init__(self, config, exchange) -> None:
        """Initialize the calibrator.

        Args:
            config: Bot configuration (reads strategy.grid.bb_period_days and bb_std).
            exchange: Exchange instance with get_daily_candles().
        """
        self.config = config
        self.exchange = exchange
        self._last_range: Optional[Dict] = None

    def compute_range(self, symbol: str) -> Dict:
        """Compute and cache the current grid range for a symbol.

        Args:
            symbol: Trading pair, e.g. 'ETH-USD'.

        Returns:
            Range dict from compute_grid_range.
        """
        grid_config = self.config.strategy.grid
        result = compute_grid_range(
            symbol=symbol,
            exchange=self.exchange,
            days=grid_config.bb_period_days,
            num_std=grid_config.bb_std,
        )
        self._last_range = result
        logger.info(
            "Grid range calibrated for %s: lower=%.4f upper=%.4f mid=%.4f",
            symbol,
            result["lower"],
            result["upper"],
            result["mid"],
        )
        return result

    def get_last_range(self) -> Optional[Dict]:
        """Return the most recently computed range, or None if not yet computed.

        Returns:
            The cached range dict, or None.
        """
        return self._last_range
