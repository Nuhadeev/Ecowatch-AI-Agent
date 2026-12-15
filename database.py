import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("/tmp/ecowatch_logs.db")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                zone TEXT NOT NULL,
                source_type TEXT NOT NULL,
                item_count INTEGER NOT NULL,
                alert_status TEXT NOT NULL,
                details TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_event(zone: str, source_type: str, item_count: int, alert_status: str, details: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO inspections (timestamp_utc, zone, source_type, item_count, alert_status, details)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, zone, source_type, item_count, alert_status, details),
        )
        conn.commit()


def fetch_events(limit: int = 100):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT id, timestamp_utc, zone, source_type, item_count, alert_status, details FROM inspections ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]