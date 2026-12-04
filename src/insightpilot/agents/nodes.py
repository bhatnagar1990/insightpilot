"""Every agent in the graph is a plain function ``state -> partial state update``.

Keeping nodes pure (no framework imports) means they are unit-testable in isolation and the
same functions run under LangGraph or the lightweight local runner.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..config import Settings
from ..guardrails.input_guard import check_input, mask_pii, ungrounded_numbers
from ..guardrails.sql_guard import check_sql, needs_human_approval
from ..llm.base import LLMClient, LLMError, complete_structured, tag
from ..memory.long_term import LongTermMemory
from ..schemas import Citation, Critique, FinalAnswer, Plan, RouteDecision, SQLDraft
from ..tools.rag import BM25Retriever
from ..tools.sql_tool import SQLTool
from . import prompts


class BudgetExceeded(LLMError):
    pass


class ApprovalRequired(Exception):
    """Raised by the local runner's interrupt to pause the graph for a human decision."""

    def __init__(self, payload: dict[str, Any]):
        super().__init__("human approval required")
        self.payload = payload


class Answer(BaseModel):
    answer: str


class Standalone(BaseModel):
    standalone_question: str


class ReActStep(BaseModel):
    thought: str
    action: str
    action_input: str = ""


class Facts(BaseModel):
    facts: list[str] = []


def _raise_for_approval(payload: dict[str, Any]) -> Any:
    raise ApprovalRequired(payload)


@dataclass
class Nodes:
    llm: LLMClient
    settings: Settings
    sql_tool: SQLTool
    retriever: BM25Retriever
    memory: LongTermMemory
    interrupt_fn: Callable[[dict[str, Any]], Any] = field(default=_raise_for_approval)

    # ---------------------------------------------------------------- helpers
    def _ask(self, state: dict, task: str, system: str, user: str, schema: type[BaseModel]):
        used = state.get("tokens_used", 0) - state.get("run_token_start", 0)
        if used > self.settings.max_tokens_per_run:
            raise BudgetExceeded(f"token budget of {self.settings.max_tokens_per_run} exceeded")
        return complete_structured(self.llm, system, user, schema, task=task)

    @staticmethod
    def _q(state: dict) -> str:
        return state.get("standalone_question") or state["question"]

    def _current_step(self, state: dict) -> dict:
        steps = (state.get("plan") or {}).get("steps", [])
        idx = state.get("step_index", 0)
        return steps[idx] if idx < len(steps) else {}

    # ---------------------------------------------------------------- guard + context
    def guard(self, state: dict) -> dict:
        """Input guardrail, and reset per-run fields (the thread state persists across turns)."""
        result = check_input(state["question"])
        return {
            "blocked_reason": None if result.allowed else result.reason,
            "run_token_start": state.get("tokens_used", 0),
            "route": None, "route_reason": "", "plan": {}, "step_index": 0,
            "sql": None, "sql_result": None, "sql_error": None, "sql_attempts": 0, "estimated_rows": 0,
            "doc_hits": [], "needs_approval": False, "approved": None,
            "draft": "", "critique": {}, "reflection_rounds": 0, "final": {},
            "standalone_question": state["question"],
        }

    def contextualize(self, state: dict) -> dict:
        """Short-term memory: rewrite follow-ups ("what about Europe?") using thread history."""
        history = state.get("history") or []
        facts = self.memory.get(state.get("user_id", "anonymous"))
        if not history:
            return {"memory_facts": facts}
        lines = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
        out, tokens = self._ask(state, "rewriter", prompts.REWRITER,
                                tag("history", lines) + "\n" + tag("question", state["question"]), Standalone)
        return {"standalone_question": out.standalone_question, "memory_facts": facts, "tokens_used": tokens}

    # ---------------------------------------------------------------- supervisor + planner
    def router(self, state: dict) -> dict:
        user = tag("question", self._q(state)) + "\n" + tag("user_facts", "\n".join(state.get("memory_facts", [])))
        out, tokens = self._ask(state, "router", prompts.ROUTER, user, RouteDecision)
        return {"route": out.route, "route_reason": out.reason, "tokens_used": tokens}

    def planner(self, state: dict) -> dict:
        user = tag("question", self._q(state)) + "\n" + tag("route", state["route"])
        plan, tokens = self._ask(state, "planner", prompts.PLANNER, user, Plan)
        return {"plan": plan.model_dump(), "step_index": 0, "tokens_used": tokens}

    # ---------------------------------------------------------------- research agent (ReAct)
    def research(self, state: dict) -> dict:
        step = self._current_step(state)
        query = step.get("instruction") or self._q(state)
        hits: list[dict] = list(state.get("doc_hits") or [])
        observations: list[str] = []
        tokens = 0
        for _ in range(3):  # bounded loop: agents must always terminate
            user = tag("question", query) + "\n" + tag("observations", "\n".join(observations))
            step_out, t = self._ask(state, "research", prompts.RESEARCH, user, ReActStep)
            tokens += t
            if step_out.action != "search_docs":
                break
            found = self.retriever.search(step_out.action_input or query, k=3)
            hits.extend(h for h in found if h not in hits)
            observations.append(json.dumps([{"source": h["source"], "heading": h["heading"]} for h in found]))
        return {"doc_hits": hits, "step_index": state.get("step_index", 0) + 1, "tokens_used": tokens}

    # ---------------------------------------------------------------- SQL agent (self-correcting)
    def sql_generate(self, state: dict) -> dict:
        step = self._current_step(state)
        context = [
            tag("schema", self.sql_tool.schema()),
            tag("question", self._q(state)),
            tag("step", step.get("instruction", "")),
            tag("user_facts", "\n".join(state.get("memory_facts", []))),
            tag("documents", "\n".join(h["text"] for h in state.get("doc_hits", []))),
        ]
        if state.get("sql_error"):
            context += [tag("previous_sql", state.get("sql")), tag("previous_error", state["sql_error"])]
        draft, tokens = self._ask(state, "sql_agent", prompts.SQL_AGENT, "\n".join(context), SQLDraft)
        return {"sql": draft.sql, "sql_error": None, "sql_attempts": state.get("sql_attempts", 0) + 1,
                "tokens_used": tokens}

    def sql_validate(self, state: dict) -> dict:
        check = check_sql(state["sql"], self.settings.max_rows)
        if not check.ok:
            return {"sql_error": "; ".join(check.errors)}
        try:
            est = self.sql_tool.estimate_rows(check.sql)
        except Exception as exc:  # e.g. "no such column" is caught before execution
            return {"sql": check.sql, "sql_error": str(exc)}
        approval = needs_human_approval(check, est, self.settings.approval_row_threshold)
        return {"sql": check.sql, "estimated_rows": est, "needs_approval": approval}

    def approval(self, state: dict) -> dict:
        """Human-in-the-loop gate. Under LangGraph ``interrupt_fn`` is ``langgraph.types.interrupt``."""
        if state.get("approved") is not None:
            return {}
        decision = self.interrupt_fn({
            "type": "sql_approval",
            "sql": state["sql"],
            "estimated_rows": state.get("estimated_rows", 0),
            "reason": "Large scan or customer-level data requested; a data owner must approve.",
        })
        return {"approved": bool(decision)}

    def sql_execute(self, state: dict) -> dict:
        if state.get("needs_approval") and state.get("approved") is False:
            return {"sql_error": "query rejected by the human reviewer", "sql_result": None}
        try:
            result = self.sql_tool.run(state["sql"], self.settings.max_rows)
            return {"sql_result": result, "sql_error": None}
        except Exception as exc:
            return {"sql_error": str(exc)}

    def advance(self, state: dict) -> dict:
        return {"step_index": state.get("step_index", 0) + 1, "sql_attempts": 0, "approved": None,
                "needs_approval": False}

    # ---------------------------------------------------------------- writer + critic (reflection)
    def _evidence(self, state: dict) -> str:
        parts = []
        if state.get("sql_result"):
            parts.append(tag("sql_result", json.dumps(state["sql_result"], default=str)))
        if state.get("sql_error"):
            parts.append(tag("sql_error", state["sql_error"]))
        if state.get("doc_hits"):
            parts.append(tag("documents", json.dumps(state["doc_hits"])))
        return "\n".join(parts)

    def writer(self, state: dict) -> dict:
        user = tag("question", self._q(state)) + "\n" + self._evidence(state)
        issues = (state.get("critique") or {}).get("issues")
        if issues:
            user += "\n" + tag("previous_draft", state.get("draft", "")) + "\n" + tag("critique", "\n".join(issues))
        out, tokens = self._ask(state, "writer", prompts.WRITER, user, Answer)
        return {"draft": out.answer, "tokens_used": tokens}

    def critic(self, state: dict) -> dict:
        evidence = self._evidence(state)
        missing = ungrounded_numbers(state["draft"], evidence)
        user = tag("question", self._q(state)) + "\n" + evidence + "\n" + tag("draft", state["draft"])
        crit, tokens = self._ask(state, "critic", prompts.CRITIC, user, Critique)
        if missing:  # deterministic check overrides the model: hallucinated numbers fail review
            crit = Critique(verdict="revise", grounded=False,
                            issues=crit.issues + [f"Numbers not found in evidence: {', '.join(missing)}"])
        return {"critique": crit.model_dump(), "reflection_rounds": state.get("reflection_rounds", 0) + 1,
                "tokens_used": tokens}

    # ---------------------------------------------------------------- terminal nodes
    def chitchat(self, state: dict) -> dict:
        out, tokens = self._ask(state, "chitchat", prompts.CHITCHAT, tag("question", state["question"]), Answer)
        return {"draft": out.answer, "tokens_used": tokens}

    def finalize(self, state: dict) -> dict:
        """Output guardrail + structured final answer."""
        if state.get("blocked_reason"):
            final = FinalAnswer(answer=f"I can't help with that: {state['blocked_reason']}", confidence=1.0)
        else:
            crit = state.get("critique") or {}
            confidence = 0.9
            if crit.get("verdict") == "revise":
                confidence -= 0.4
            if state.get("sql_error"):
                confidence -= 0.4
            confidence -= 0.05 * max(0, state.get("sql_attempts", 1) - 1)
            seen, citations = set(), []
            for h in state.get("doc_hits", []):
                if h["source"] not in seen and len(citations) < 3:
                    seen.add(h["source"])
                    citations.append(Citation(source=h["source"], snippet=h["text"][:200]))
            final = FinalAnswer(answer=mask_pii(state.get("draft", "")), citations=citations,
                                sql=state.get("sql"), confidence=round(max(0.05, min(confidence, 1.0)), 2))
        return {"final": final.model_dump(),
                "history": [{"role": "user", "content": state["question"]},
                            {"role": "assistant", "content": final.answer}]}

    def remember(self, state: dict) -> dict:
        """Long-term memory write: extract durable user facts after each turn."""
        if state.get("blocked_reason"):
            return {}
        out, tokens = self._ask(state, "memory_extractor", prompts.MEMORY, tag("question", state["question"]), Facts)
        for fact in out.facts:
            self.memory.add(state.get("user_id", "anonymous"), fact)
        return {"tokens_used": tokens}
