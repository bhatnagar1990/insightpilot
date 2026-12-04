# Agentic AI concepts, explained with this codebase

A study guide: each section explains a concept in plain words, then points at the exact code.

## 1. Agent vs. workflow vs. chain
A **chain** always runs the same steps. A **workflow** follows a fixed graph. An **agent** lets a model decide
what to do next (which tool, whether to retry, when to stop). InsightPilot is a *hybrid*: the graph fixes the
safe boundaries (guardrails, approval, budgets) while LLM-driven nodes decide the route, the plan, the SQL and
whether a draft is good enough. This "agents inside a controlled graph" style is how most production systems work.

## 2. State and reducers (LangGraph)
All nodes read and write one shared `AgentState` (`schemas.py`). A node returns only the keys it changes.
Keys annotated with `operator.add` are **reducers**: updates are appended instead of overwritten, which is how
`trace`, `history` and `tokens_used` accumulate across nodes.

## 3. Supervisor / router
`Nodes.router` asks the model for a `RouteDecision` (`sql`, `docs`, `hybrid`, `chitchat`). Conditional edges
(`after_router`) send the state to the right specialist. One model call decides who does the work.

## 4. Plan-and-Execute
For multi-part questions, `Nodes.planner` returns a `Plan` with ordered steps. `next_step()` dispatches each
step to the docs or SQL agent and goes to the writer when steps run out. Planning first lets later steps use
earlier results (the SQL agent uses the fiscal-calendar rule the research agent found).

## 5. ReAct (Reason + Act)
`Nodes.research` loops: the model writes a *thought*, chooses an *action* (`search_docs` or `finish`), sees the
*observation*, and repeats. The loop is capped at 3 iterations: every agent loop needs a hard stop.

## 6. Tool use and self-correction
The SQL agent writes SQL. Code then validates it (`sql_guard.check_sql`) and asks the database for a query plan
(`EXPLAIN`) *before* running it. If anything fails, the error message is fed back into the next prompt
(`<previous_error>`), and the agent fixes its own query. `MAX_SQL_RETRIES` bounds the loop. The offline
`FakeLLM` deliberately makes a mistake on trend questions so you can watch this happen
(`sql_generate` appears twice in the trajectory).

## 7. RAG (Retrieval-Augmented Generation)
`tools/rag.py` splits markdown by heading (keeps each chunk on one topic), then ranks chunks with **BM25**,
a strong keyword-based ranking function. Retrieved chunks go into the writer's prompt, and their file names
become **citations** in the final answer. Swapping in embeddings means implementing the same `search()` method.

## 8. Reflection
The writer drafts; the critic reviews. Two checks are combined:
* an LLM review (does it answer the question?);
* a deterministic **grounding check** (`ungrounded_numbers`): every number in the draft must appear in the
  tool evidence. If not, the critic forces a rewrite. `test_reflection_catches_hallucination` proves it.

## 9. Structured outputs
Every model call returns JSON validated against a Pydantic model. If validation fails,
`complete_structured` retries once with the validation error in the prompt. Downstream code never
parses free text.

## 10. Human-in-the-loop (HITL)
Customer-level queries or large scans pause the graph. Under LangGraph, `interrupt()` saves the state through
the checkpointer and returns control to the caller. The API exposes `/approve`; the CLI asks `Approve? [y/N]`.
On resume, the graph continues from the same node with the decision.

## 11. Memory
* **Short-term** (per `thread_id`): conversation history in graph state, persisted by the checkpointer.
  `contextualize` rewrites follow-ups like "what about APAC?" into standalone questions.
* **Long-term** (per `user_id`): `remember` extracts durable facts ("User focuses on the Europe region")
  into SQLite. In a new conversation, "revenue for my region" resolves to Europe.

## 12. Guardrails and defence in depth
Layers, from outside in:
1. input guard: prompt-injection patterns, policy (no writes, no bulk customer export), length limit;
2. SQL guard: SELECT-only, single statement, table allowlist, no email column, forced `LIMIT`;
3. the database connection itself is **read-only** (`mode=ro`), so even a guard bug cannot change data;
4. output guard: PII masking and grounding.
Blocked questions never reach the model (zero tokens spent).

## 13. Reliability and cost
`ResilientLLM` retries with exponential backoff, then falls back to another provider. `Nodes._ask` enforces a
per-run token budget. The tracer records tokens per node and estimates cost.

## 14. Observability
Each node is wrapped by `traced()`, recording latency, tokens and a summary of its output. Spans are written to
`traces/<run>.jsonl`. You can always answer "why did the agent do that?" by reading the trajectory.

## 15. MCP (Model Context Protocol)
`mcp_server.py` publishes the tools (and the entire agent) over MCP, so any MCP-capable client or another agent
can use them. Note that the same SQL guardrail protects the MCP tool.

## 16. Evaluation
Agents fail in two ways: wrong answer, or right answer via the wrong path. `evals/` therefore scores both
outcomes (answer accuracy, citations) and trajectories (route, ordered node recall), plus safety. CI runs it
on every push, so a prompt or code change that breaks behaviour fails the build.
