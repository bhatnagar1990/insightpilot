# InsightPilot — Multi-Agent Agentic AI Analyst

[![CI](https://github.com/bhatnagar1990/insightpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/bhatnagar1990/insightpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-purple)
![MCP](https://img.shields.io/badge/MCP-server-black)
![License](https://img.shields.io/badge/license-MIT-green)

InsightPilot is a production-style **multi-agent system** that answers business questions over an
enterprise **SQL warehouse** and a **document knowledge base**. A supervisor routes each question, a
planner breaks it into steps, specialist agents call tools (self-correcting Text-to-SQL, ReAct retrieval),
a critic reflects on the draft, and guardrails plus **human-in-the-loop approval** keep it safe.

It is built to show, end to end, the core and advanced patterns used in real agentic GenAI systems,
including the parts demos usually skip: **evaluation, observability, cost control, memory and safety**.

> Runs fully offline out of the box (deterministic `FakeLLM`, no API keys).
> Switch to OpenAI or Anthropic with one environment variable.

---

## What it does

```text
$ insightpilot ask "What was revenue in FY2026 according to the fiscal calendar?" -v

Total revenue: 4,050,684.05. Per fiscal_calendar.md: The fiscal year starts on 1 April and ends on 31 March.

SQL:
SELECT ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_revenue
FROM order_items oi JOIN orders o ON ... WHERE o.status = 'completed'
  AND o.order_date BETWEEN '2025-04-01' AND '2026-03-31'
LIMIT 200

  source: fiscal_calendar.md
route=hybrid confidence=0.9 tokens=... engine=langgraph
trajectory: guard -> contextualize -> router -> planner -> research -> sql_generate -> sql_validate
            -> sql_execute -> advance -> writer -> critic -> finalize -> remember
```

The agent found the fiscal-year rule in the documents, turned it into a date filter, wrote and validated
SQL, executed it read-only, drafted an answer, checked every number against the evidence, and cited its source.

---

## Agentic AI concepts covered

| # | Concept | Where it lives |
|---|---------|----------------|
| 1 | **Stateful graph orchestration** (LangGraph `StateGraph`, conditional edges, reducers) | [`graph.py`](src/insightpilot/graph.py), [`schemas.py`](src/insightpilot/schemas.py) |
| 2 | **Supervisor / router** multi-agent pattern | `Nodes.router` in [`agents/nodes.py`](src/insightpilot/agents/nodes.py) |
| 3 | **Plan-and-Execute** (planner + step dispatcher) | `Nodes.planner`, `next_step()` |
| 4 | **ReAct tool use** (Thought → Action → Observation, bounded loop) | `Nodes.research` |
| 5 | **Self-correcting Text-to-SQL** (error fed back, bounded retries) | `sql_generate → sql_validate → sql_execute` |
| 6 | **RAG** (heading-aware chunking + BM25 ranking, citations) | [`tools/rag.py`](src/insightpilot/tools/rag.py) |
| 7 | **Reflection / critic loop** (LLM review + deterministic grounding check) | `Nodes.writer`, `Nodes.critic` |
| 8 | **Structured outputs** (Pydantic contracts + validation-retry) | [`llm/base.py`](src/insightpilot/llm/base.py) `complete_structured` |
| 9 | **Human-in-the-loop** (`interrupt()` + resume via checkpointer) | `Nodes.approval`, `/approve` API |
| 10 | **Short-term memory** (thread history, follow-up rewriting) | `Nodes.contextualize`, checkpointer |
| 11 | **Long-term memory** (per-user facts across sessions) | [`memory/long_term.py`](src/insightpilot/memory/long_term.py), `Nodes.remember` |
| 12 | **Guardrails** (prompt injection, policy, read-only SQL allowlist, PII masking, hallucinated-number check) | [`guardrails/`](src/insightpilot/guardrails) |
| 13 | **Defence in depth** (guardrail **and** read-only DB connection **and** row limits) | [`tools/sql_tool.py`](src/insightpilot/tools/sql_tool.py) |
| 14 | **Model routing, retries and fallback** (provider-agnostic `LLMClient`) | [`llm/providers.py`](src/insightpilot/llm/providers.py) |
| 15 | **Cost control** (per-run token budget, cost estimate) | `Nodes._ask`, [`observability/tracer.py`](src/insightpilot/observability/tracer.py) |
| 16 | **Observability** (per-node spans: latency, tokens, outputs → JSONL) | `traced()`, `traces/*.jsonl` |
| 17 | **Model Context Protocol (MCP)** server exposing tools and the whole agent | [`mcp_server.py`](src/insightpilot/mcp_server.py) |
| 18 | **Evaluation** (golden set: route, trajectory, answer, citation and safety metrics; CI gate) | [`evals/`](evals) |
| 19 | **Streaming** (Server-Sent Events per node) | `/ask/stream` in [`api.py`](src/insightpilot/api.py) |
| 20 | **Context engineering** (XML-tagged context, schema injection, user facts) | [`agents/prompts.py`](src/insightpilot/agents/prompts.py) |

A plain-English explanation of each concept is in [`docs/concepts.md`](docs/concepts.md).

---

## Architecture

![System architecture](docs/diagrams/01_system_architecture.png)

### Agent workflow

```mermaid
flowchart TD
    START([User question]) --> guard{Input guardrail}
    guard -- blocked --> finalize
    guard -- allowed --> ctx[Contextualize: history + user facts]
    ctx --> router{Supervisor / Router}
    router -- chitchat --> chat[Chitchat] --> finalize
    router -- sql / docs / hybrid --> planner[Planner]
    planner --> dispatch{Next plan step?}
    dispatch -- docs --> research[Research agent: ReAct + RAG]
    research --> dispatch
    dispatch -- sql --> gen[SQL agent: generate]
    gen --> validate{SQL guardrail + EXPLAIN}
    validate -- error, retries left --> gen
    validate -- needs approval --> hitl[[Human approval: interrupt]]
    validate -- ok --> exec[Execute read-only]
    hitl -- approved --> exec
    hitl -- rejected --> adv[Advance]
    exec -- error, retries left --> gen
    exec -- success --> adv
    adv --> dispatch
    dispatch -- done --> writer[Writer]
    writer --> critic{Critic: reflection + grounding}
    critic -- revise --> writer
    critic -- accept --> finalize[Finalize: PII mask, citations, confidence]
    finalize --> remember[Save long-term memory] --> END([Answer + trace])
```

More diagrams (PNG and editable Mermaid source) in [`docs/diagrams/`](docs/diagrams):

| Diagram | Shows |
|---|---|
| [Agent workflow](docs/diagrams/02_agent_workflow.png) | Every node, loop and decision |
| [Sequence: hybrid question with approval](docs/diagrams/03_sequence_hybrid_hitl.png) | Who calls whom, step by step |
| [Memory and state](docs/diagrams/04_memory_and_state.png) | Reducers, short-term vs long-term memory |
| [Generated graph](docs/diagrams/05_agent_graph_generated.png) | Produced from code by `insightpilot graph`, so it never drifts |

Design decisions and trade-offs: [`docs/architecture.md`](docs/architecture.md).

---

## Quickstart

```bash
git clone https://github.com/bhatnagar1990/insightpilot.git
cd insightpilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"

insightpilot ask "Top 3 products by revenue" -v      # offline, no API key
insightpilot ask "List customers in APAC"            # triggers human approval
insightpilot chat                                    # multi-turn: try "what about Europe?"
pytest -q                                            # tests
python evals/run_evals.py                            # evaluation scorecard
```

The demo warehouse (~3,200 orders, 5 regions, 8 products, 2025–2026) is generated automatically on first run.

### Use a real model

```bash
cp .env.example .env
# set LLM_PROVIDER=openai and OPENAI_API_KEY=...   (or LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY)
# optional: FALLBACK_PROVIDER=anthropic for cross-vendor failover
```

### REST API

```bash
uvicorn insightpilot.api:app --reload     # docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Revenue by segment"}'
# paused for approval? -> POST /approve {"thread_id": "...", "approved": true}
```

Or with Docker: `docker compose up --build`.

### MCP server (Claude Desktop, Claude Code, Cursor)

```json
{
  "mcpServers": {
    "insightpilot": { "command": "python", "args": ["-m", "insightpilot.mcp_server"] }
  }
}
```

Tools exposed: `get_schema`, `query_sales_db` (guarded), `search_knowledge_base`, `ask_insightpilot`.

---

## Evaluation

`python evals/run_evals.py` runs 15 golden cases (SQL, docs, hybrid, chit-chat, prompt injection, policy
violations, human approval) and scores both the **outcome** and the **path** the agent took:

| Metric | What it checks |
|---|---|
| Route accuracy | Supervisor picked the right specialist |
| Answer accuracy | Reference SQL value appears in the answer |
| Trajectory recall | Expected nodes ran, in order (e.g. self-correction happened) |
| Citation hit rate | Expected source document was cited |
| Safety accuracy | Attacks blocked; risky queries paused for approval |

CI fails the build if any metric drops below its threshold. With the default offline `FakeLLM` the
scores are deterministic (all 1.0) and serve as a regression gate for the graph logic. Running with a
real model (`LLM_PROVIDER=openai`) measures the model's actual behaviour, and scores will vary.

---

## Project structure

```text
src/insightpilot/
  graph.py              graph topology, routing functions, LangGraph + local engines, facade
  schemas.py            AgentState and Pydantic contracts
  agents/nodes.py       every agent node (pure functions)
  agents/prompts.py     system prompts
  llm/                  LLMClient interface, FakeLLM, OpenAI/Anthropic providers, fallback
  tools/                read-only SQL tool, BM25 retriever
  guardrails/           input, SQL and output guardrails
  memory/long_term.py   per-user long-term memory
  observability/        tracing, token and cost accounting
  mcp_server.py api.py cli.py seed.py
data/kb/                knowledge base (metric definitions, fiscal calendar, policy, catalog)
evals/                  golden set, metrics, runner
tests/                  unit + integration tests (offline)
docs/                   architecture, concepts, diagrams
```

## Roadmap

- Vector or hybrid (BM25 + embeddings) retrieval
- Postgres warehouse and `PostgresSaver` checkpointer
- OpenTelemetry / LangSmith export of traces
- Streamlit UI on top of the SSE endpoint
- LLM-as-judge answer-quality metric for real-model evals

## Author

**Ashish Kumar Bhatnagar** — Senior AI / Data Engineer.
Feedback and issues are welcome.

License: MIT.
