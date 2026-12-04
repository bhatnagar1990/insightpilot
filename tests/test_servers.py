import importlib.util
import json

import pytest


def test_mcp_tools_work():
    from insightpilot import mcp_server
    assert "orders" in mcp_server.get_schema()
    assert "error" in json.loads(mcp_server.query_sales_db("DROP TABLE orders"))
    assert json.loads(mcp_server.query_sales_db("SELECT COUNT(*) AS n FROM regions"))["rows"] == [[5]]
    assert json.loads(mcp_server.search_knowledge_base("fiscal quarters calendar"))[0]["source"] == "fiscal_calendar.md"


@pytest.mark.skipif(importlib.util.find_spec("fastapi") is None, reason="fastapi not installed")
def test_api_endpoints():
    # Call the endpoint functions directly: this tests our API logic without depending on the
    # ASGI test client stack (newer FastAPI telemetry middleware can clash with OpenTelemetry versions).
    from insightpilot import api
    assert api.health()["status"] == "ok"
    assert api.ask(api.AskRequest(question="Revenue by segment"))["status"] == "done"
    paused = api.ask(api.AskRequest(question="List customers in APAC"))
    assert paused["status"] == "awaiting_approval"
    assert api.approve(api.ApproveRequest(thread_id=paused["thread_id"], approved=False))["status"] == "done"
    assert api.graph()["mermaid"].startswith("flowchart TD")
