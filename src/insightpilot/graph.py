"""The agent graph: topology, routing logic and two interchangeable runtimes.

* ``LangGraphEngine`` compiles the graph with LangGraph (``StateGraph`` + checkpointer +
  ``interrupt`` for human-in-the-loop). This is the production runtime.
* ``LocalEngine`` executes the *same* nodes and routing functions with a ~60-line loop. It has
  no dependencies, so the project runs anywhere and the tests never need network access.

The topology lives in one place (``EDGES`` / ``CONDITIONAL``) and both engines, plus the
Mermaid diagram generator, read from it, so the docs can never drift from the code.
"""
from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from .agents.nodes import ApprovalRequired, BudgetExceeded, Nodes
from .config import Settings, get_settings
from .llm.base import LLMClient
from .llm.providers import get_llm
from .memory.long_term import LongTermMemory
from .observability.tracer import estimate_cost, traced, write_trace
from .seed import ensure_db
from .tools.rag import BM25Retriever
from .tools.sql_tool import SQLTool

END = "__end__"
NODE_NAMES = ["guard", "contextualize", "router", "planner", "research", "sql_generate", "sql_validate",
              "approval", "sql_execute", "advance", "writer", "critic", "chitchat", "finalize", "remember"]
REDUCERS = {"trace", "history", "tokens_used"}


# ------------------------------------------------------------------ routing functions (pure)
def after_guard(state: dict) -> str:
    return "finalize" if state.get("blocked_reason") else "contextualize"


def after_router(state: dict) -> str:
    return "chitchat" if state.get("route") == "chitchat" else "planner"


def next_step(state: dict) -> str:
    steps = (state.get("plan") or {}).get("steps", [])
    idx = state.get("step_index", 0)
    if idx >= len(steps):
        return "writer"
    return "sql_generate" if steps[idx]["agent"] == "sql" else "research"


def make_after_validate(max_retries: int) -> Callable[[dict], str]:
    def after_validate(state: dict) -> str:
        if state.get("sql_error"):
            return "sql_generate" if state.get("sql_attempts", 0) <= max_retries else "advance"
        return "approval" if state.get("needs_approval") else "sql_execute"
    return after_validate


def after_approval(state: dict) -> str:
    return "sql_execute" if state.get("approved") else "advance"


def make_after_execute(max_retries: int) -> Callable[[dict], str]:
    def after_execute(state: dict) -> str:
        retryable = state.get("sql_error") and "rejected" not in state["sql_error"]
        if retryable and state.get("sql_attempts", 0) <= max_retries:
            return "sql_generate"
        return "advance"
    return after_execute


def make_after_critic(max_rounds: int) -> Callable[[dict], str]:
    def after_critic(state: dict) -> str:
        crit = state.get("critique") or {}
        if crit.get("verdict") == "revise" and state.get("reflection_rounds", 0) <= max_rounds:
            return "writer"
        return "finalize"
    return after_critic


EDGES: list[tuple[str, str]] = [
    ("contextualize", "router"),
    ("sql_generate", "sql_validate"),
    ("writer", "critic"),
    ("chitchat", "finalize"),
    ("finalize", "remember"),
    ("remember", END),
]


def conditional_edges(s: Settings) -> dict[str, tuple[Callable[[dict], str], list[str]]]:
    steps = ["sql_generate", "research", "writer"]
    return {
        "guard": (after_guard, ["finalize", "contextualize"]),
        "router": (after_router, ["chitchat", "planner"]),
        "planner": (next_step, steps),
        "research": (next_step, steps),
        "advance": (next_step, steps),
        "sql_validate": (make_after_validate(s.max_sql_retries), ["sql_generate", "advance", "approval", "sql_execute"]),
        "approval": (after_approval, ["sql_execute", "advance"]),
        "sql_execute": (make_after_execute(s.max_sql_retries), ["sql_generate", "advance"]),
        "critic": (make_after_critic(s.max_reflection_rounds), ["writer", "finalize"]),
    }


def mermaid(settings: Settings | None = None) -> str:
    """Render the live graph topology as a Mermaid flowchart."""
    s = settings or get_settings()
    lines = ["flowchart TD", "    START([START]) --> guard"]
    for a, b in EDGES:
        lines.append(f"    {a} --> {'END([END])' if b == END else b}")
    for src, (_, targets) in conditional_edges(s).items():
        for t in targets:
            lines.append(f"    {src} -.-> {t}")
    return "\n".join(lines)


# ------------------------------------------------------------------ engines
def _merge(state: dict, update: dict) -> None:
    for k, v in update.items():
        if k in REDUCERS:
            state[k] = (state.get(k) or (0 if k == "tokens_used" else [])) + v
        else:
            state[k] = v


class LocalEngine:
    """Dependency-free runtime with checkpoint-style thread state and interrupt/resume."""

    def __init__(self, nodes: Nodes, settings: Settings):
        self.settings = settings
        self.fns = {n: traced(n, getattr(nodes, n)) for n in NODE_NAMES}
        self.static = dict(EDGES)
        self.cond = conditional_edges(settings)
        self.threads: dict[str, dict] = {}          # short-term memory (like MemorySaver)
        self.paused: dict[str, str] = {}            # thread_id -> node waiting for a human

    def _next(self, node: str, state: dict) -> str:
        if node in self.cond:
            return self.cond[node][0](state)
        return self.static[node]

    def stream(self, inputs: dict | None, thread_id: str, resume: Any = None) -> Iterator[tuple[str, dict]]:
        state = self.threads.setdefault(thread_id, {"thread_id": thread_id})
        if resume is not None:
            node = self.paused.pop(thread_id)
            state["approved"] = bool(resume)
        else:
            state.update(inputs or {})
            node = "guard"
        for _ in range(100):  # hard recursion limit, like LangGraph's
            if node == END:
                return
            try:
                update = self.fns[node](state)
            except ApprovalRequired as req:
                self.paused[thread_id] = node
                yield "__interrupt__", req.payload
                return
            _merge(state, update)
            yield node, update
            node = self._next(node, state)
        raise RuntimeError("recursion limit reached")

    def state(self, thread_id: str) -> dict:
        return self.threads.get(thread_id, {})


class LangGraphEngine:
    """Production runtime: LangGraph StateGraph + checkpointer + interrupt()."""

    def __init__(self, nodes: Nodes, settings: Settings, checkpointer: Any = None):
        from langgraph.graph import END as LG_END
        from langgraph.graph import START, StateGraph
        from langgraph.types import interrupt

        from .schemas import AgentState

        nodes.interrupt_fn = interrupt
        g = StateGraph(AgentState)
        for n in NODE_NAMES:
            g.add_node(n, traced(n, getattr(nodes, n)))
        g.add_edge(START, "guard")
        for a, b in EDGES:
            g.add_edge(a, LG_END if b == END else b)
        for src, (fn, targets) in conditional_edges(settings).items():
            g.add_conditional_edges(src, fn, {t: t for t in targets})
        if checkpointer is None:
            from langgraph.checkpoint.memory import MemorySaver
            checkpointer = MemorySaver()
        self.graph = g.compile(checkpointer=checkpointer)

    def stream(self, inputs: dict | None, thread_id: str, resume: Any = None) -> Iterator[tuple[str, dict]]:
        from langgraph.types import Command

        config = {"configurable": {"thread_id": thread_id}}
        payload = Command(resume=resume) if resume is not None else inputs
        for chunk in self.graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield "__interrupt__", update[0].value
                else:
                    yield node, update or {}

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)


# ------------------------------------------------------------------ facade
class InsightPilot:
    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None, engine: str = "auto"):
        self.settings = s = settings or get_settings()
        ensure_db(s.db_path)
        self.nodes = Nodes(llm=llm or get_llm(s), settings=s, sql_tool=SQLTool(s.db_path),
                           retriever=BM25Retriever(s.kb_dir), memory=LongTermMemory(s.memory_db))
        self.engine_name = engine
        if engine in ("auto", "langgraph"):
            try:
                self.engine = LangGraphEngine(self.nodes, s)
                self.engine_name = "langgraph"
            except ImportError:
                if engine == "langgraph":
                    raise
                self.engine, self.engine_name = LocalEngine(self.nodes, s), "local"
        else:
            self.engine = LocalEngine(self.nodes, s)

    def stream(self, question: str | None = None, *, user_id: str = "anonymous", thread_id: str | None = None,
               resume: Any = None) -> Iterator[tuple[str, dict]]:
        inputs = None if resume is not None else {"question": question, "user_id": user_id, "thread_id": thread_id}
        return self.engine.stream(inputs, thread_id or "default", resume)

    def _run(self, question: str | None, user_id: str, thread_id: str, resume: Any = None) -> dict[str, Any]:
        spans, interrupt_payload, error = [], None, None
        try:
            for node, update in self.stream(question, user_id=user_id, thread_id=thread_id, resume=resume):
                if node == "__interrupt__":
                    interrupt_payload = update
                else:
                    spans.extend(update.get("trace", []))
        except BudgetExceeded as exc:
            error = str(exc)
        state = self.engine.state(thread_id)
        tokens = sum(s.get("tokens", 0) for s in spans)
        result = {
            "status": "error" if error else "awaiting_approval" if interrupt_payload else "done",
            "thread_id": thread_id,
            "route": state.get("route") or ("blocked" if state.get("blocked_reason") else None),
            "answer": None if (interrupt_payload or error) else state.get("final"),
            "approval": interrupt_payload,
            "error": error,
            "trajectory": [s["node"] for s in spans],
            "tokens": tokens,
            "est_cost_usd": estimate_cost(tokens, self.settings.primary_model)
            if self.settings.llm_provider != "fake" else 0.0,
            "latency_ms": round(sum(s["ms"] for s in spans), 2),
            "engine": self.engine_name,
        }
        write_trace(self.settings.trace_dir, f"{thread_id}-{uuid.uuid4().hex[:8]}", spans,
                    {k: v for k, v in result.items() if k != "answer"})
        result["trace"] = spans
        return result

    def ask(self, question: str, *, user_id: str = "anonymous", thread_id: str | None = None) -> dict[str, Any]:
        return self._run(question, user_id, thread_id or uuid.uuid4().hex[:12])

    def resume(self, thread_id: str, approved: bool) -> dict[str, Any]:
        return self._run(None, "anonymous", thread_id, resume=approved)

    def state(self, thread_id: str) -> dict:
        return copy.deepcopy(self.engine.state(thread_id))
