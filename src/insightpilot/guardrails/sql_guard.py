"""Deterministic SQL guardrails: the LLM proposes SQL, code decides whether it may run.

Never trust model-generated SQL. These checks enforce a read-only allowlist, a single
statement, a row limit, PII protection, and flag queries that need human approval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum|reindex|grant|revoke)\b",
    re.IGNORECASE,
)
ALLOWED_TABLES = {"regions", "products", "customers", "orders", "order_items"}
PII_COLUMNS = re.compile(r"\bemail\b", re.IGNORECASE)
TABLE_REF = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)
AGGREGATE = re.compile(r"\b(count|sum|avg|min|max|group\s+by)\b", re.IGNORECASE)
CTE_NAME = re.compile(r"(?:with|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s*\(", re.IGNORECASE)


@dataclass
class SQLCheck:
    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    tables: set[str] = field(default_factory=set)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)


def check_sql(sql: str, max_rows: int = 200) -> SQLCheck:
    cleaned = _strip_comments(sql).strip().rstrip(";").strip()
    errors: list[str] = []
    if ";" in cleaned:
        errors.append("multiple statements are not allowed")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        errors.append("only SELECT / WITH queries are allowed")
    if FORBIDDEN.search(cleaned):
        errors.append("write or admin keywords are not allowed (read-only access)")
    if PII_COLUMNS.search(cleaned):
        errors.append("selecting the email column is not allowed (PII policy)")

    ctes = {m.lower() for m in CTE_NAME.findall(cleaned)}
    tables = {t.lower() for t in TABLE_REF.findall(cleaned)} - ctes
    unknown = tables - ALLOWED_TABLES
    if unknown:
        errors.append(f"unknown tables: {', '.join(sorted(unknown))}")

    if not errors and not re.search(r"\blimit\s+\d+\s*$", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned}\nLIMIT {max_rows}"
    return SQLCheck(ok=not errors, sql=cleaned, errors=errors, tables=tables)


def needs_human_approval(check: SQLCheck, estimated_rows: int, threshold: int) -> bool:
    """HITL policy: large scans or customer-level data need a data owner's approval."""
    customer_level = "customers" in check.tables and not AGGREGATE.search(check.sql)
    return estimated_rows > threshold or customer_level
