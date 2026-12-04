"""Typed contracts shared by every agent.

Structured outputs are a core agentic pattern: each LLM call must return JSON that
validates against one of these Pydantic models, so downstream code never parses free text.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

Route = Literal["sql", "docs", "hybrid", "chitchat", "blocked"]


class RouteDecision(BaseModel):
    route: Route
    reason: str = Field(description="One sentence explaining the routing choice")


class PlanStep(BaseModel):
    id: int
    agent: Literal["sql", "docs"]
    instruction: str


class Plan(BaseModel):
    goal: str
    steps: list[PlanStep] = Field(min_length=1, max_length=5)


class SQLDraft(BaseModel):
    sql: str
    rationale: str


class Critique(BaseModel):
    verdict: Literal["accept", "revise"]
    grounded: bool = Field(description="Every number in the draft appears in tool results")
    issues: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    source: str
    snippet: str


class FinalAnswer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    sql: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class AgentState(TypedDict, total=False):
    """The single shared state object that flows through the LangGraph graph.

    Fields annotated with ``operator.add`` are *reducers*: when several nodes write to them,
    LangGraph appends instead of overwriting (used for the execution trace).
    """

    # input
    question: str
    user_id: str
    thread_id: str
    # context engineering: short-term conversation history (per thread) + long-term facts (per user)
    history: Annotated[list[dict[str, str]], operator.add]
    standalone_question: str
    memory_facts: list[str]
    run_token_start: int
    # guardrails + routing
    blocked_reason: str | None
    route: Route
    route_reason: str
    # planning
    plan: dict[str, Any]
    step_index: int
    # tool results
    sql: str | None
    sql_result: dict[str, Any] | None
    sql_error: str | None
    sql_attempts: int
    estimated_rows: int
    doc_hits: list[dict[str, Any]]
    # human in the loop
    needs_approval: bool
    approved: bool | None
    # generation + reflection
    draft: str
    critique: dict[str, Any]
    reflection_rounds: int
    final: dict[str, Any]
    # observability
    trace: Annotated[list[dict[str, Any]], operator.add]
    tokens_used: Annotated[int, operator.add]
