from insightpilot.llm.base import LLMResponse, complete_structured, extract_json
from insightpilot.llm.fake import FakeLLM
from insightpilot.llm.providers import ResilientLLM
from insightpilot.memory.long_term import LongTermMemory
from insightpilot.schemas import RouteDecision
from insightpilot.tools.rag import BM25Retriever
from insightpilot.tools.sql_tool import SQLTool


def test_sql_tool_is_read_only(settings):
    tool = SQLTool(settings.db_path)
    try:
        tool.run("DELETE FROM regions")
        raised = False
    except Exception:
        raised = True
    assert raised, "connection must be opened read-only"
    assert tool.run("SELECT COUNT(*) FROM regions")["rows"] == [[5]]


def test_rag_finds_fiscal_calendar(settings):
    hits = BM25Retriever(settings.kb_dir).search("when does the fiscal year start")
    assert hits and hits[0]["source"] == "fiscal_calendar.md"


def test_long_term_memory_roundtrip(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db")
    mem.add("u1", "User focuses on the APAC region.")
    mem.add("u1", "User focuses on the APAC region.")  # deduplicated
    assert mem.get("u1") == ["User focuses on the APAC region."]
    assert mem.get("u2") == []


def test_extract_json_tolerates_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


class FlakyJSON:
    """Returns invalid JSON first, then valid: exercises the structured-output retry."""
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user, *, task):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(text='{"route": "spreadsheet"}')
        assert "previous reply was invalid" in user
        return LLMResponse(text='{"route": "sql", "reason": "numbers"}')


def test_structured_output_self_corrects():
    out, _ = complete_structured(FlakyJSON(), "sys", "q", RouteDecision, task="router")
    assert out.route == "sql"


class Down:
    name = "down"

    def complete(self, system, user, *, task):
        raise ConnectionError("provider outage")


def test_resilient_llm_falls_back():
    llm = ResilientLLM(Down(), FakeLLM(), retries=1, backoff=0)
    resp = llm.complete("s", "<question>\nhello\n</question>", task="chitchat")
    assert "InsightPilot" in resp.text and llm.fallback_count == 1
