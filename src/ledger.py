"""SQLite trade ledger — every trade is written before the order is sent."""

import json
import sqlite3
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional


CREATE_TRADES_TABLE = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    mode TEXT NOT NULL,
    entry_time TIMESTAMP,
    entry_price REAL,
    entry_order_id TEXT,
    size REAL,
    tp_price REAL,
    sl_price REAL,
    exit_time TIMESTAMP,
    exit_price REAL,
    exit_reason TEXT,
    fees_paid REAL,
    pnl REAL,
    signal_reasons TEXT,
    strategy TEXT DEFAULT 'scalping',
    grid_level INTEGER,
    paired_order_id TEXT
);
"""

CREATE_GRID_CALIBRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS grid_calibrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    computed_at TIMESTAMP,
    lower_bound REAL,
    upper_bound REAL,
    mid_price REAL,
    levels INTEGER,
    spacing_pct REAL
);
"""

CREATE_DAILY_EQUITY_TABLE = """
CREATE TABLE IF NOT EXISTS daily_equity (
    date DATE PRIMARY KEY,
    mode TEXT,
    starting_equity REAL,
    ending_equity REAL,
    realized_pnl REAL,
    trade_count INTEGER
);
"""

CREATE_GRID_HEALTH_TABLE = """
CREATE TABLE IF NOT EXISTS grid_health (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    recorded_at TIMESTAMP NOT NULL,
    success INTEGER NOT NULL,
    used_fallback INTEGER NOT NULL DEFAULT 0
);
"""

CREATE_REGIME_SNAPSHOTS_TABLE = """
CREATE TABLE IF NOT EXISTS regime_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    recorded_at TIMESTAMP NOT NULL,
    regime TEXT NOT NULL,
    adx REAL,
    hurst REAL,
    bb_width REAL
);
"""

CREATE_INDEX_MODE = """
CREATE INDEX IF NOT EXISTS idx_trades_mode ON trades(mode);
"""

CREATE_INDEX_ENTRY_TIME = """
CREATE INDEX IF NOT EXISTS idx_trades_entry_time ON trades(entry_time);
"""

CREATE_INDEX_GRID_HEALTH = """
CREATE INDEX IF NOT EXISTS idx_grid_health_symbol_time ON grid_health(symbol, recorded_at);
"""

CREATE_INDEX_REGIME_SNAPSHOTS = """
CREATE INDEX IF NOT EXISTS idx_regime_snapshots_symbol_time ON regime_snapshots(symbol, recorded_at);
"""


class Ledger:
    """Persistent SQLite record of all trades and daily equity snapshots."""

    def __init__(self, db_path: str) -> None:
        """Initialize the ledger database, creating tables if needed.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Open a new connection with row_factory set for dict-like rows.

        Returns:
            SQLite connection.
        """
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_schema(self) -> None:
        """Create tables, indexes, and run column-level migrations."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(CREATE_TRADES_TABLE)
        cursor.execute(CREATE_DAILY_EQUITY_TABLE)
        cursor.execute(CREATE_GRID_CALIBRATIONS_TABLE)
        cursor.execute(CREATE_GRID_HEALTH_TABLE)
        cursor.execute(CREATE_REGIME_SNAPSHOTS_TABLE)
        cursor.execute(CREATE_INDEX_MODE)
        cursor.execute(CREATE_INDEX_ENTRY_TIME)
        cursor.execute(CREATE_INDEX_GRID_HEALTH)
        cursor.execute(CREATE_INDEX_REGIME_SNAPSHOTS)
        self._migrate_trades_columns(cursor)
        conn.commit()
        conn.close()

    def _migrate_trades_columns(self, cursor: "sqlite3.Cursor") -> None:
        """Add new columns to trades if they do not already exist (ALTER TABLE).

        SQLite does not support IF NOT EXISTS on ALTER TABLE, so we check
        PRAGMA table_info first.

        Args:
            cursor: Open database cursor.
        """
        cursor.execute("PRAGMA table_info(trades)")
        existing_columns = {row[1] for row in cursor.fetchall()}

        if "strategy" not in existing_columns:
            cursor.execute("ALTER TABLE trades ADD COLUMN strategy TEXT DEFAULT 'scalping'")
        if "grid_level" not in existing_columns:
            cursor.execute("ALTER TABLE trades ADD COLUMN grid_level INTEGER")
        if "paired_order_id" not in existing_columns:
            cursor.execute("ALTER TABLE trades ADD COLUMN paired_order_id TEXT")

    def insert_trade_open(
        self,
        symbol: str,
        mode: str,
        entry_time: datetime,
        entry_price: float,
        entry_order_id: str,
        size: float,
        tp_price: float,
        sl_price: float,
        signal_reasons: Dict,
        strategy: str = "scalping",
        grid_level: Optional[int] = None,
        paired_order_id: Optional[str] = None,
    ) -> int:
        """Record a new trade intent before sending the order.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            mode: 'backtest', 'paper', or 'live'.
            entry_time: UTC time of the entry signal.
            entry_price: Intended entry limit price.
            entry_order_id: Order ID returned by the exchange.
            size: Position size in base currency.
            tp_price: Take-profit price (0.0 for DCA — no TP).
            sl_price: Stop-loss price (0.0 for DCA/grid — no hard SL).
            signal_reasons: Dict of condition name to bool from signals.py.
            strategy: One of 'scalping', 'dca', 'grid'.
            grid_level: Grid level index if strategy == 'grid'.
            paired_order_id: Paired order ID for grid round-trip tracking.

        Returns:
            The auto-incremented row id.
        """
        signal_reasons_json = json.dumps(signal_reasons)
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO trades
                (symbol, mode, entry_time, entry_price, entry_order_id, size,
                 tp_price, sl_price, signal_reasons, strategy, grid_level, paired_order_id)
            VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                symbol,
                mode,
                entry_time.isoformat(),
                entry_price,
                entry_order_id,
                size,
                tp_price,
                sl_price,
                signal_reasons_json,
                strategy,
                grid_level,
                paired_order_id,
            ),
        )
        trade_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return trade_id

    def update_trade_close(
        self,
        trade_id: int,
        exit_time: datetime,
        exit_price: float,
        exit_reason: str,
        fees_paid: float,
        pnl: float,
    ) -> None:
        """Update an existing trade row with exit information.

        Args:
            trade_id: Row id from insert_trade_open.
            exit_time: UTC time of the exit.
            exit_price: Actual fill price on exit.
            exit_reason: One of 'tp', 'sl', 'trailing_stop', 'early_exit', 'error'.
            fees_paid: Total fees charged for this trade round-trip.
            pnl: Realized profit or loss in quote currency.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE trades
            SET exit_time = ?,
                exit_price = ?,
                exit_reason = ?,
                fees_paid = ?,
                pnl = ?
            WHERE id = ?
            """,
            (
                exit_time.isoformat(),
                exit_price,
                exit_reason,
                fees_paid,
                pnl,
                trade_id,
            ),
        )
        conn.commit()
        conn.close()

    def record_daily_equity(
        self,
        equity_date: date,
        mode: str,
        starting_equity: float,
        ending_equity: float,
        realized_pnl: float,
        trade_count: int,
    ) -> None:
        """Insert or replace the daily equity snapshot.

        Args:
            equity_date: The UTC date.
            mode: 'backtest', 'paper', or 'live'.
            starting_equity: Equity at the start of the day.
            ending_equity: Equity at the end of the day.
            realized_pnl: Sum of PnL for the day.
            trade_count: Number of trades completed today.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO daily_equity
                (date, mode, starting_equity, ending_equity, realized_pnl, trade_count)
            VALUES
                (?, ?, ?, ?, ?, ?)
            """,
            (
                equity_date.isoformat(),
                mode,
                starting_equity,
                ending_equity,
                realized_pnl,
                trade_count,
            ),
        )
        conn.commit()
        conn.close()

    def get_all_trades(self, mode: Optional[str] = None) -> List[Dict]:
        """Retrieve all completed trades, optionally filtered by mode.

        Args:
            mode: If provided, filter to only this mode.

        Returns:
            List of trade dicts with all columns.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        if mode is not None:
            cursor.execute("SELECT * FROM trades WHERE mode = ? ORDER BY entry_time", (mode,))
        else:
            cursor.execute("SELECT * FROM trades ORDER BY entry_time")
        rows = cursor.fetchall()
        conn.close()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def get_trades_in_range(
        self,
        start: datetime,
        end: datetime,
        mode: Optional[str] = None,
    ) -> List[Dict]:
        """Retrieve trades with entry_time in [start, end].

        Args:
            start: Start of the range (inclusive).
            end: End of the range (inclusive).
            mode: If provided, filter to only this mode.

        Returns:
            List of trade dicts.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        if mode is not None:
            cursor.execute(
                """
                SELECT * FROM trades
                WHERE entry_time >= ? AND entry_time <= ? AND mode = ?
                ORDER BY entry_time
                """,
                (start.isoformat(), end.isoformat(), mode),
            )
        else:
            cursor.execute(
                """
                SELECT * FROM trades
                WHERE entry_time >= ? AND entry_time <= ?
                ORDER BY entry_time
                """,
                (start.isoformat(), end.isoformat()),
            )
        rows = cursor.fetchall()
        conn.close()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def get_open_trades(self, mode: str) -> List[Dict]:
        """Retrieve trades that have no exit_time (crash recovery).

        Args:
            mode: Mode to filter by.

        Returns:
            List of open trade dicts.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM trades
            WHERE exit_time IS NULL AND mode = ?
            ORDER BY entry_time
            """,
            (mode,),
        )
        rows = cursor.fetchall()
        conn.close()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def get_trades_by_strategy(self, strategy: str, mode: Optional[str] = None) -> List[Dict]:
        """Retrieve all trades for a specific sub-strategy.

        Args:
            strategy: One of 'scalping', 'dca', 'grid'.
            mode: If provided, filter to this mode.

        Returns:
            List of trade dicts.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        if mode is not None:
            cursor.execute(
                "SELECT * FROM trades WHERE strategy = ? AND mode = ? ORDER BY entry_time",
                (strategy, mode),
            )
        else:
            cursor.execute(
                "SELECT * FROM trades WHERE strategy = ? ORDER BY entry_time",
                (strategy,),
            )
        rows = cursor.fetchall()
        conn.close()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def get_trades_by_symbol(self, symbol: str, mode: Optional[str] = None) -> List[Dict]:
        """Retrieve all trades for a specific symbol.

        Args:
            symbol: Trading pair, e.g. 'SOL-USD'.
            mode: If provided, filter to this mode.

        Returns:
            List of trade dicts ordered by entry_time.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        if mode is not None:
            cursor.execute(
                "SELECT * FROM trades WHERE symbol = ? AND mode = ? ORDER BY entry_time",
                (symbol, mode),
            )
        else:
            cursor.execute(
                "SELECT * FROM trades WHERE symbol = ? ORDER BY entry_time",
                (symbol,),
            )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_grid_cycles_by_symbol(self, symbol: str) -> List[Dict]:
        """Retrieve completed grid round trips (filled buy + sell) for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            List of closed grid trade dicts (pnl is not None).
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM trades
            WHERE symbol = ? AND strategy = 'grid' AND pnl IS NOT NULL
            ORDER BY entry_time
            """,
            (symbol,),
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_open_positions_by_symbol(self, symbol: str) -> List[Dict]:
        """Retrieve open (unfilled exit) grid positions for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            List of open trade dicts for the given symbol.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM trades
            WHERE symbol = ? AND exit_time IS NULL
            ORDER BY entry_time
            """,
            (symbol,),
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def insert_grid_calibration(
        self,
        symbol: str,
        computed_at: datetime,
        lower_bound: float,
        upper_bound: float,
        mid_price: float,
        levels: int,
        spacing_pct: float,
    ) -> int:
        """Record a grid calibration event.

        Args:
            symbol: Trading pair.
            computed_at: UTC time of calibration.
            lower_bound: BB lower bound used as grid floor.
            upper_bound: BB upper bound used as grid ceiling.
            mid_price: 20-day mean close price.
            levels: Number of grid levels.
            spacing_pct: Spacing between levels as a fraction.

        Returns:
            The auto-incremented row id.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO grid_calibrations
                (symbol, computed_at, lower_bound, upper_bound, mid_price, levels, spacing_pct)
            VALUES
                (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                symbol,
                computed_at.isoformat(),
                lower_bound,
                upper_bound,
                mid_price,
                levels,
                spacing_pct,
            ),
        )
        cal_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return cal_id

    def get_grid_calibrations(self, symbol: str) -> List[Dict]:
        """Retrieve all grid calibration records for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            List of calibration dicts ordered by computed_at ascending.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM grid_calibrations WHERE symbol = ? ORDER BY computed_at",
            (symbol,),
        )
        rows = cursor.fetchall()
        conn.close()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def record_grid_health(
        self,
        symbol: str,
        success: bool,
        used_fallback: bool = False,
    ) -> int:
        """Record a calibration attempt outcome for a symbol.

        Args:
            symbol: Trading pair.
            success: True if calibration succeeded (price obtained and grid set up).
            used_fallback: True if the cached price from the FILL_CHECK loop was used.

        Returns:
            The auto-incremented row id.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO grid_health (symbol, recorded_at, success, used_fallback)
            VALUES (?, ?, ?, ?)
            """,
            (
                symbol,
                datetime.now(tz=timezone.utc).isoformat(),
                1 if success else 0,
                1 if used_fallback else 0,
            ),
        )
        row_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return row_id

    def get_calibration_success_rate(
        self, symbol: str, days: int = 30
    ) -> Optional[float]:
        """Return the calibration success rate for a symbol over the last N days.

        Args:
            symbol: Trading pair.
            days: Look-back window in days.

        Returns:
            Success rate as a float in [0.0, 1.0], or None if no records exist.
        """
        since = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COUNT(*) as total, SUM(success) as successes
            FROM grid_health
            WHERE symbol = ? AND recorded_at >= ?
            """,
            (symbol, since),
        )
        row = cursor.fetchone()
        conn.close()
        if row is None or row["total"] == 0:
            return None
        return float(row["successes"]) / float(row["total"])

    def get_calibration_symbols_with_data(self, days: int = 30) -> List[str]:
        """Return symbols that have grid_health records within the last N days.

        Args:
            days: Look-back window in days.

        Returns:
            List of distinct symbol strings.
        """
        since = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT DISTINCT symbol FROM grid_health WHERE recorded_at >= ?",
            (since,),
        )
        rows = cursor.fetchall()
        conn.close()
        return [row["symbol"] for row in rows]

    def record_regime_snapshot(
        self,
        symbol: str,
        regime: str,
        adx: float,
        hurst: float,
        bb_width: float,
    ) -> int:
        """Record the classified market regime and its component indicators.

        Args:
            symbol: Trading pair, e.g. 'ETH-USD'.
            regime: Regime label, e.g. 'range', 'trend', 'uncertain'.
            adx: The ADX value at classification time.
            hurst: The Hurst exponent at classification time.
            bb_width: The Bollinger band width at classification time.

        Returns:
            The auto-incremented row id.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO regime_snapshots (symbol, recorded_at, regime, adx, hurst, bb_width)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                symbol,
                datetime.now(tz=timezone.utc).isoformat(),
                regime,
                adx,
                hurst,
                bb_width,
            ),
        )
        row_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return row_id

    def get_regime_snapshots(self, symbol: str, days: int = 30) -> List[Dict]:
        """Retrieve regime snapshots for a symbol over the last N days.

        Args:
            symbol: Trading pair.
            days: Look-back window in days.

        Returns:
            List of snapshot dicts ordered by recorded_at ascending.
        """
        since = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM regime_snapshots
            WHERE symbol = ? AND recorded_at >= ?
            ORDER BY recorded_at
            """,
            (symbol, since),
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_latest_regime(self, symbol: str) -> Optional[str]:
        """Return the most recently recorded regime label for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            The latest regime string, or None if no snapshot exists.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT regime FROM regime_snapshots
            WHERE symbol = ?
            ORDER BY recorded_at DESC
            LIMIT 1
            """,
            (symbol,),
        )
        row = cursor.fetchone()
        conn.close()
        if row is None:
            return None
        return str(row["regime"])
