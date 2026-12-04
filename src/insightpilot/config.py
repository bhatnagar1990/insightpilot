"""Central configuration, loaded from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # LLM: "fake" runs fully offline (deterministic), "openai" or "anthropic" use real models.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "fake"))
    primary_model: str = field(default_factory=lambda: _env("PRIMARY_MODEL", "gpt-4o-mini"))
    fallback_model: str = field(default_factory=lambda: _env("FALLBACK_MODEL", "gpt-4o-mini"))
    fallback_provider: str = field(default_factory=lambda: _env("FALLBACK_PROVIDER", "fake"))

    # Budgets and safety limits
    max_tokens_per_run: int = field(default_factory=lambda: int(_env("MAX_TOKENS_PER_RUN", "20000")))
    max_sql_retries: int = field(default_factory=lambda: int(_env("MAX_SQL_RETRIES", "2")))
    max_reflection_rounds: int = field(default_factory=lambda: int(_env("MAX_REFLECTION_ROUNDS", "1")))
    max_rows: int = field(default_factory=lambda: int(_env("MAX_ROWS", "200")))
    # Queries estimated to scan more rows than this need human approval (HITL).
    approval_row_threshold: int = field(default_factory=lambda: int(_env("APPROVAL_ROW_THRESHOLD", "20000")))

    # Storage
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT / "data" / "sales.db"))))
    kb_dir: Path = field(default_factory=lambda: Path(_env("KB_DIR", str(ROOT / "data" / "kb"))))
    memory_db: Path = field(default_factory=lambda: Path(_env("MEMORY_DB", str(ROOT / "data" / "memory.db"))))
    checkpoint_db: Path = field(default_factory=lambda: Path(_env("CHECKPOINT_DB", str(ROOT / "data" / "checkpoints.db"))))
    trace_dir: Path = field(default_factory=lambda: Path(_env("TRACE_DIR", str(ROOT / "traces"))))


def get_settings() -> Settings:
    return Settings()
