"""Observability: per-node spans with latency, token usage and estimated cost.

Every node is wrapped by ``traced``; spans are appended to ``state["trace"]`` (a reducer
field) and written to ``traces/<run_id>.jsonl``. The format maps cleanly onto OpenTelemetry
or LangSmith spans if you want to export them later.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

# USD per 1M tokens (input, output). Illustrative; update for your provider's current price list.
PRICES = {"fake-llm": (0.0, 0.0), "gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.0)}


def estimate_cost(tokens: int, model: str = "gpt-4o-mini") -> float:
    inp, out = PRICES.get(model, (1.0, 3.0))
    return round(tokens * (0.7 * inp + 0.3 * out) / 1_000_000, 6)


def _summary(update: dict[str, Any]) -> dict[str, Any]:
    keep = {}
    for k, v in update.items():
        if k in ("trace",):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            keep[k] = v if not isinstance(v, str) else v[:160]
        elif isinstance(v, dict) and "row_count" in v:
            keep[k] = {"row_count": v["row_count"]}
        elif isinstance(v, list):
            keep[k] = f"<{len(v)} items>"
    return keep


def traced(name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
    @wraps(fn)
    def wrapper(state: dict) -> dict:
        start = time.perf_counter()
        update = fn(state) or {}
        span = {
            "node": name,
            "ms": round((time.perf_counter() - start) * 1000, 2),
            "tokens": update.get("tokens_used", 0),
            "output": _summary(update),
        }
        update = dict(update)
        update["trace"] = [span]
        return update

    return wrapper


def write_trace(trace_dir: Path, run_id: str, spans: list[dict], meta: dict[str, Any]) -> Path:
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{run_id}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "run", **meta}) + "\n")
        for span in spans:
            f.write(json.dumps({"type": "span", **span}, default=str) + "\n")
    return path
