"""SQLite persistence layer for PromoMind AI campaigns and approval workflow."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "database" / "campaigns.db"


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection and ensure the campaigns table exists."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize required campaign tables if not already present."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS planned_campaigns (
            campaign_id TEXT PRIMARY KEY,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            customer_segment TEXT NOT NULL,
            location TEXT NOT NULL,
            promotion_type TEXT NOT NULL,
            discount_percentage REAL NOT NULL,
            estimated_demand INTEGER NOT NULL,
            estimated_revenue REAL NOT NULL,
            estimated_profit REAL NOT NULL,
            estimated_margin_pct REAL NOT NULL,
            recommendation_score REAL NOT NULL,
            risk_summary TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Pending',
            reviewer_notes TEXT DEFAULT '',
            source TEXT NOT NULL DEFAULT 'Planned',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def execute_query(
    query: str,
    params: tuple[Any, ...] = (),
    db_path: Path | str = DEFAULT_DB_PATH,
    fetch: bool = False,
) -> list[dict[str, Any]]:
    """Execute a parameterized SQLite query safely."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(query, params)
        if fetch:
            rows = [dict(row) for row in cur.fetchall()]
            return rows
        conn.commit()
        return []
    finally:
        conn.close()
