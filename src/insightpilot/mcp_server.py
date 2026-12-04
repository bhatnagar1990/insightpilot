"""Model Context Protocol (MCP) server.

Exposes InsightPilot's tools to any MCP client (Claude Desktop, Claude Code, Cursor, other agents):
the same guarded SQL tool, the knowledge-base retriever and the full multi-agent pipeline.

Run:  python -m insightpilot.mcp_server            (stdio transport)
"""
from __future__ import annotations

import json

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .config import get_settings
from .guardrails.sql_guard import check_sql
from .seed import ensure_db
from .tools.rag import BM25Retriever
from .tools.sql_tool import SQLTool

settings = get_settings()
ensure_db(settings.db_path)
server = _Server("insightpilot", instructions="Enterprise sales analytics: guarded read-only SQL, knowledge-base search, and a multi-agent analyst.")
_sql = SQLTool(settings.db_path)
_rag = BM25Retriever(settings.kb_dir)
_pilot = None


@server.tool()
def get_schema() -> str:
    """Return the sales warehouse schema (tables and columns)."""
    return _sql.schema()


@server.tool()
def query_sales_db(sql: str) -> str:
    """Run a read-only SQLite SELECT against the sales warehouse. Writes and PII columns are blocked."""
    check = check_sql(sql, settings.max_rows)
    if not check.ok:
        return json.dumps({"error": check.errors})
    return json.dumps(_sql.run(check.sql, settings.max_rows), default=str)


@server.tool()
def search_knowledge_base(query: str, k: int = 3) -> str:
    """Search metric definitions, fiscal calendar, data policies and product catalog."""
    return json.dumps(_rag.search(query, k=k))


@server.tool()
def ask_insightpilot(question: str, user_id: str = "mcp-user") -> str:
    """Ask the full multi-agent pipeline (routing, planning, SQL, RAG, reflection, guardrails)."""
    global _pilot
    if _pilot is None:
        from .graph import InsightPilot

        _pilot = InsightPilot(settings)
    result = _pilot.ask(question, user_id=user_id)
    if result["status"] == "awaiting_approval":
        return json.dumps({"status": "needs_human_approval", "details": result["approval"]})
    return json.dumps({"status": result["status"], "answer": result["answer"], "trajectory": result["trajectory"]})


if __name__ == "__main__":
    server.run("stdio")
