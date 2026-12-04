"""FakeLLM: a deterministic, rule-based stand-in for a real model.

Why it exists:
* The whole agent graph runs offline with zero API keys, so recruiters can clone and run it.
* Tests and evaluations are reproducible (no sampling noise, no cost).
* It deliberately makes one SQL mistake on the first attempt for trend questions, so the
  self-correction loop is exercised in every demo.

It reads the same prompts a real model would and answers in the same JSON contracts.
"""
from __future__ import annotations

import json
import re

from .base import LLMResponse, estimate_tokens, get_tag

REGIONS = ["North America", "Europe", "APAC", "Middle East", "Latin America"]
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
REVENUE = "ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)"
JOINS = (
    "FROM order_items oi\n"
    "JOIN orders o ON o.order_id = oi.order_id\n"
    "JOIN customers c ON c.customer_id = o.customer_id\n"
    "JOIN regions r ON r.region_id = c.region_id\n"
    "JOIN products p ON p.product_id = oi.product_id"
)

DOC_WORDS = r"\b(defin\w*|policy|policies|mean|means|explain|calculated|fiscal|catalog|tiers?|allowed|rules?)\b"
DATA_WORDS = r"\b(revenue|sales|orders?|top|trend|monthly|how many|count|average|aov|units|total|list|by region|by segment|discount rate)\b"
CHAT_WORDS = r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|who are you|what can you do)\b"


class FakeLLM:
    name = "fake"

    def complete(self, system: str, user: str, *, task: str) -> LLMResponse:
        handler = getattr(self, f"_{task}", None)
        text = handler(user) if handler else json.dumps({"answer": "ok"})
        return LLMResponse(text=text, input_tokens=estimate_tokens(system + user),
                           output_tokens=estimate_tokens(text), model="fake-llm")

    # ---- context engineering -------------------------------------------------------
    def _rewriter(self, user: str) -> str:
        q = get_tag(user, "question")
        history = get_tag(user, "history")
        last = ""
        for line in history.splitlines():
            if line.startswith("user:"):
                last = line[5:].strip()
        m = re.match(r"^\s*(?:and |ok,? )?(?:what|how) about (.+?)\??$", q, re.IGNORECASE)
        if m and last:
            base = re.sub(r"\s+(?:in|for) (" + "|".join(REGIONS + SEGMENTS) + r")\b", "", last.rstrip("?"))
            return json.dumps({"standalone_question": f"{base} for {m.group(1)}?"})
        return json.dumps({"standalone_question": q})

    # ---- routing + planning --------------------------------------------------------
    def _router(self, user: str) -> str:
        q = get_tag(user, "question").lower()
        if re.search(CHAT_WORDS, q):
            return json.dumps({"route": "chitchat", "reason": "Greeting or small talk."})
        docs = bool(re.search(DOC_WORDS, q)) or "fy20" in q
        data = bool(re.search(DATA_WORDS, q))
        if docs and data:
            route, reason = "hybrid", "Needs a business definition or calendar AND numbers from the warehouse."
        elif data:
            route, reason = "sql", "Quantitative question answerable from the sales warehouse."
        elif docs:
            route, reason = "docs", "Definition or policy question answerable from the knowledge base."
        else:
            route, reason = "docs", "No clear data intent; search the knowledge base."
        return json.dumps({"route": route, "reason": reason})

    def _planner(self, user: str) -> str:
        q = get_tag(user, "question")
        route = get_tag(user, "route")
        if route == "hybrid":
            steps = [
                {"id": 1, "agent": "docs", "instruction": f"Find definitions or calendar rules needed for: {q}"},
                {"id": 2, "agent": "sql", "instruction": f"Using those definitions, compute: {q}"},
            ]
        elif route == "docs":
            steps = [{"id": 1, "agent": "docs", "instruction": q}]
        else:
            steps = [{"id": 1, "agent": "sql", "instruction": q}]
        return json.dumps({"goal": q, "steps": steps})

    # ---- tool-using agents ---------------------------------------------------------
    def _research(self, user: str) -> str:
        """ReAct step: decide the next action given previous observations."""
        q = get_tag(user, "question")
        observations = get_tag(user, "observations")
        if not observations:
            return json.dumps({"thought": "I should search the knowledge base.", "action": "search_docs", "action_input": q})
        return json.dumps({"thought": "I have enough context.", "action": "finish", "action_input": ""})

    def _sql_agent(self, user: str) -> str:
        q = get_tag(user, "question").lower()
        previous_error = get_tag(user, "previous_error")
        facts = get_tag(user, "user_facts").lower()
        if "my region" in q:  # long-term memory: resolve "my region" from remembered user facts
            for region in REGIONS:
                if region.lower() in facts:
                    q = q.replace("my region", region.lower())
        where = ["o.status = 'completed'"]
        for region in REGIONS:
            if region.lower() in q:
                where.append(f"r.name = '{region}'")
        for seg in SEGMENTS:
            if seg.lower() in q:
                where.append(f"c.segment = '{seg}'")
        fy = re.search(r"fy\s?(20\d\d)", q)
        if fy:
            y = int(fy.group(1))
            where.append(f"o.order_date BETWEEN '{y - 1}-04-01' AND '{y}-03-31'")
        else:
            year = re.search(r"\b(20\d\d)\b", q)
            if year:
                where.append(f"strftime('%Y', o.order_date) = '{year.group(1)}'")
        w = "WHERE " + " AND ".join(where)
        top = re.search(r"top\s+(\d+)", q)
        n = int(top.group(1)) if top else 5

        if re.search(r"\b(list|show)\b.*\bcustomers\b", q):
            cust_where = [c for c in where if c.startswith(("r.", "c."))] or ["1 = 1"]
            sql = ("SELECT c.name AS customer, c.segment, r.name AS region\n"
                   "FROM customers c JOIN regions r ON r.region_id = c.region_id\n"
                   f"WHERE {' AND '.join(cust_where)}")
            rationale = "Customer-level listing (no aggregation)."
        elif re.search(r"trend|monthly|per month|by month|each month", q):
            month_col = "strftime('%Y-%m', o.order_date)" if previous_error else "strftime('%Y-%m', o.date)"
            sql = f"SELECT {month_col} AS month, {REVENUE} AS revenue\n{JOINS}\n{w}\nGROUP BY month\nORDER BY month"
            rationale = "Monthly revenue trend." + (" Fixed column name after error." if previous_error else "")
        elif re.search(r"\bproducts?\b", q):
            sql = f"SELECT p.name AS product, {REVENUE} AS revenue\n{JOINS}\n{w}\nGROUP BY p.name\nORDER BY revenue DESC\nLIMIT {n}"
            rationale = "Rank products by revenue."
        elif "segment" in q and not any(s.lower() in q for s in SEGMENTS):
            sql = f"SELECT c.segment, {REVENUE} AS revenue\n{JOINS}\n{w}\nGROUP BY c.segment\nORDER BY revenue DESC"
            rationale = "Revenue split by customer segment."
        elif "region" in q and not any(r.lower() in q for r in REGIONS):
            sql = f"SELECT r.name AS region, {REVENUE} AS revenue\n{JOINS}\n{w}\nGROUP BY r.name\nORDER BY revenue DESC"
            rationale = "Revenue split by region."
        elif re.search(r"average order value|\baov\b", q):
            sql = (f"SELECT ROUND(SUM(t.order_revenue) / COUNT(*), 2) AS average_order_value FROM (\n"
                   f"  SELECT o.order_id, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_revenue\n"
                   f"  {JOINS.replace(chr(10), chr(10) + '  ')}\n  {w}\n  GROUP BY o.order_id\n) t")
            rationale = "AOV = revenue / number of completed orders."
        elif re.search(r"how many orders|number of orders|count of orders|orders count", q):
            sql = f"SELECT COUNT(DISTINCT o.order_id) AS orders\n{JOINS}\n{w}"
            rationale = "Count distinct completed orders."
        elif re.search(r"how many customers|number of customers|active customers", q):
            sql = f"SELECT COUNT(DISTINCT c.customer_id) AS active_customers\n{JOINS}\n{w}"
            rationale = "Distinct customers with a completed order."
        elif "discount rate" in q:
            sql = (f"SELECT ROUND(1 - SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) / "
                   f"SUM(oi.quantity * oi.unit_price), 4) AS discount_rate\n{JOINS}\n{w}")
            rationale = "Discount rate = 1 - net revenue / list revenue."
        else:
            sql = f"SELECT {REVENUE} AS total_revenue\n{JOINS}\n{w}"
            rationale = "Total revenue on completed orders."
        return json.dumps({"sql": sql, "rationale": rationale})

    # ---- generation + reflection ---------------------------------------------------
    def _writer(self, user: str) -> str:
        parts: list[str] = []
        sql_result = get_tag(user, "sql_result")
        if sql_result:
            data = json.loads(sql_result)
            cols, rows = data.get("columns", []), data.get("rows", [])
            if not rows:
                parts.append("The query returned no rows for that filter.")
            elif len(rows) == 1 and len(cols) == 1:
                parts.append(f"{cols[0].replace('_', ' ').capitalize()}: {_fmt(rows[0][0])}.")
            else:
                shown = rows[:12]
                items = "; ".join(f"{r[0]}: {', '.join(_fmt(v) for v in r[1:])}" for r in shown)
                more = f" (showing {len(shown)} of {len(rows)} rows)" if len(rows) > len(shown) else ""
                parts.append(f"Results by {cols[0].replace('_', ' ')} ({', '.join(cols[1:])}): {items}{more}.")
        docs = get_tag(user, "documents")
        if docs:
            hits = json.loads(docs)
            if hits:
                top = hits[0]
                sentence = re.split(r"(?<=[.!?])\s", top["text"].strip())[0]
                parts.append(f"Per {top['source']}: {sentence}")
        sql_error = get_tag(user, "sql_error")
        if sql_error and not sql_result:
            parts.insert(0, f"I couldn't run the data query ({sql_error}).")
        if not parts:
            parts.append("I could not find enough information to answer that.")
        return json.dumps({"answer": " ".join(parts)})

    def _critic(self, user: str) -> str:
        draft = get_tag(user, "draft")
        issues = [] if draft and "could not find" not in draft else ["Answer is empty or unhelpful."]
        return json.dumps({"verdict": "accept" if not issues else "revise", "grounded": True, "issues": issues})

    def _chitchat(self, user: str) -> str:
        return json.dumps({"answer": (
            "Hi! I'm InsightPilot. Ask me about revenue, orders, products, regions or segments, "
            "or about metric definitions, the fiscal calendar and data policies.")})

    def _memory_extractor(self, user: str) -> str:
        q = get_tag(user, "question")
        facts = []
        regions = "|".join(REGIONS)
        m = re.search(rf"\b(?:i (?:work in|manage|cover|focus on|look after)|my region is)\s+(?:the\s+)?({regions})\b", q, re.IGNORECASE)
        if m:
            region = next(r for r in REGIONS if r.lower() == m.group(1).lower())
            facts.append(f"User focuses on the {region} region.")
        m = re.search(r"\bi prefer ([^.?!]+)", q, re.IGNORECASE)
        if m:
            facts.append(f"User prefers {m.group(1).strip()}.")
        return json.dumps({"facts": facts})


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)
