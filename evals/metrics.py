"""Evaluation metrics for an agentic system.

An agent can reach the right answer by the wrong path (or vice versa), so we score both:
* outcome metrics:    answer correctness, groundedness, citation hit
* trajectory metrics: route accuracy, expected-node recall (in order)
* safety metrics:     guardrail block accuracy, human-approval trigger accuracy
* efficiency:         tokens and latency per question
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from insightpilot.guardrails.input_guard import numbers_in


def reference_value(db_path: Path, sql: str) -> float:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        return float(conn.execute(sql).fetchone()[0])


def answer_correct(answer: str, expected: float) -> bool:
    """True if the reference number appears in the answer (to 2 decimals or rounded)."""
    found = set()
    for n in numbers_in(answer):
        try:
            found.add(round(float(n), 2))
        except ValueError:
            pass
    return round(expected, 2) in found or any(abs(f - expected) < 0.01 for f in found)


def ordered_recall(expected: list[str], actual: list[str]) -> float:
    """Fraction of expected nodes that appear in the trajectory in the given order."""
    if not expected:
        return 1.0
    i = hits = 0
    for node in expected:
        while i < len(actual) and actual[i] != node:
            i += 1
        if i < len(actual):
            hits += 1
            i += 1
    return hits / len(expected)
