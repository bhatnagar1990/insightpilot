"""Long-term memory: durable facts about each user that persist across conversations.

Short-term memory (the current conversation) lives in the LangGraph checkpointer, keyed by
``thread_id``. Long-term memory is keyed by ``user_id`` and survives new threads, so the
agent remembers, for example, which region a user cares about.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class LongTermMemory:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS facts (user_id TEXT, fact TEXT, created_at TEXT, "
                      "PRIMARY KEY (user_id, fact))")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def add(self, user_id: str, fact: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR IGNORE INTO facts VALUES (?, ?, ?)",
                      (user_id, fact.strip(), datetime.now(timezone.utc).isoformat()))

    def get(self, user_id: str, limit: int = 10) -> list[str]:
        with self._conn() as c:
            rows = c.execute("SELECT fact FROM facts WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                             (user_id, limit)).fetchall()
        return [r[0] for r in rows]

    def forget(self, user_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
