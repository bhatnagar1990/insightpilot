# Architecture and design decisions

![Agent workflow](diagrams/02_agent_workflow.png)

## Components

| Layer | Responsibility | Key files |
|---|---|---|
| Interfaces | CLI, REST + SSE API, MCP server | `cli.py`, `api.py`, `mcp_server.py` |
| Orchestration | Graph topology, routing, HITL, engines | `graph.py` |
| Agents | Router, planner, research (ReAct), SQL, writer, critic, memory | `agents/nodes.py`, `agents/prompts.py` |
| Model access | Provider-agnostic client, structured output, retries, fallback | `llm/` |
| Tools | Read-only SQL, BM25 retrieval | `tools/` |
| Safety | Input, SQL and output guardrails | `guardrails/` |
| State | Checkpointer (short-term), SQLite facts (long-term) | `graph.py`, `memory/` |
| Quality | Tracing, cost, evaluation | `observability/`, `evals/` |

## Request lifecycle

![Sequence](diagrams/03_sequence_hybrid_hitl.png)

## Decisions and trade-offs

**Nodes are pure functions.** Every agent is `state -> partial update` with dependencies injected through the
`Nodes` dataclass. They can be unit-tested without a framework or network, and the same code runs under
LangGraph or the local engine.

**One topology, two engines.** `EDGES` and `conditional_edges()` are the single source of truth. `LangGraphEngine`
compiles them into a LangGraph `StateGraph` (production: checkpointer, `interrupt`, streaming). `LocalEngine`
interprets the same topology in a small loop, so the project also runs where LangGraph cannot be installed. The
Mermaid diagram is generated from the same data (`insightpilot graph`).

**Deterministic checks beat model judgement for safety.** The model *proposes* SQL; code *decides* whether it
runs. The critic's grounding check is also deterministic. Model-based checks are added on top, never instead.

**Bounded loops everywhere.** SQL retries, reflection rounds, ReAct iterations, the token budget and the graph
recursion limit each cap a loop that could otherwise run forever.

**Offline FakeLLM.** A rule-based model implementing the same JSON contracts makes the project runnable with no
keys, makes tests deterministic, and makes evals a true regression gate for the orchestration logic. Real-model
quality is measured by running the same evals with `LLM_PROVIDER=openai|anthropic`.

**BM25 before embeddings.** For a small, term-heavy knowledge base (metric names, policies), lexical retrieval is
strong, free and explainable. The `search()` interface allows a vector or hybrid retriever later.

## Scaling to production

* Swap SQLite for Postgres/Snowflake/BigQuery; keep the read-only role and guardrails.
* Use `PostgresSaver` (or Redis) as the checkpointer so paused HITL runs survive restarts and scale horizontally.
* Export spans to OpenTelemetry or LangSmith; alert on budget breaches and fallback rate.
* Add an LLM-as-judge metric and grow the golden set from real user questions.
