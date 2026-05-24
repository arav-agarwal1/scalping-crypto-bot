"""SQLite trade ledger — every trade is written before the order is sent."""

import json
import sqlite3
from datetime import date
from datetime import datetime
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
    signal_reasons TEXT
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

CREATE_INDEX_MODE = """
CREATE INDEX IF NOT EXISTS idx_trades_mode ON trades(mode);
"""

CREATE_INDEX_ENTRY_TIME = """
CREATE INDEX IF NOT EXISTS idx_trades_entry_time ON trades(entry_time);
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
        """Create tables and indexes if they do not already exist."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(CREATE_TRADES_TABLE)
        cursor.execute(CREATE_DAILY_EQUITY_TABLE)
        cursor.execute(CREATE_INDEX_MODE)
        cursor.execute(CREATE_INDEX_ENTRY_TIME)
        conn.commit()
        conn.close()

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
    ) -> int:
        """Record a new trade intent before sending the order.

        Args:
            symbol: Trading pair, e.g. 'BTC-USD'.
            mode: 'backtest', 'paper', or 'live'.
            entry_time: UTC time of the entry signal.
            entry_price: Intended entry limit price.
            entry_order_id: Order ID returned by the exchange.
            size: Position size in base currency.
            tp_price: Take-profit price.
            sl_price: Stop-loss price.
            signal_reasons: Dict of condition name to bool from signals.py.

        Returns:
            The auto-incremented row id.
        """
        signal_reasons_json = json.dumps(signal_reasons)
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO trades
                (symbol, mode, entry_time, entry_price, entry_order_id, size, tp_price, sl_price, signal_reasons)
            VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
