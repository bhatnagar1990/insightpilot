"""SQL tools: schema introspection, cost estimation and read-only execution.

The database connection itself is opened read-only (``mode=ro``) — defence in depth on top
of the SQL guardrail, so even a guardrail bug cannot modify data.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any


class SQLTool:
    def __init__(self, db_path: Path, timeout_s: float = 5.0):
        self.db_path = Path(db_path)
        self.timeout_s = timeout_s
        self._row_counts: dict[str, int] | None = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=self.timeout_s)
        return conn

    def schema(self) -> str:
        """Compact schema description used as context for the SQL agent."""
        with self._connect() as conn:
            lines = []
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
                cols = ", ".join(f"{c[1]} {c[2]}" for c in conn.execute(f"PRAGMA table_info({name})"))
                lines.append(f"{name}({cols})")
        return "\n".join(lines)

    def row_counts(self) -> dict[str, int]:
        if self._row_counts is None:
            with self._connect() as conn:
                tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                self._row_counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        return self._row_counts

    def estimate_rows(self, sql: str) -> int:
        """Estimate rows scanned from the query plan: full-table SCANs cost the table size.

        Index SEARCHes are treated as cheap. This is a heuristic, like a cost-based
        optimiser's estimate, and is what the human-approval gate uses.
        """
        counts = self.row_counts()
        with self._connect() as conn:
            plan = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        total = 0
        for row in plan:
            detail = str(row[-1])
            m = re.match(r"SCAN (\w+)", detail)
            if m and m.group(1) in counts:
                total += counts[m.group(1)]
        return total

    def run(self, sql: str, max_rows: int = 200) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = [list(r) for r in cur.fetchmany(max_rows + 1)]
        truncated = len(rows) > max_rows
        return {"columns": columns, "rows": rows[:max_rows], "row_count": min(len(rows), max_rows),
                "truncated": truncated}
