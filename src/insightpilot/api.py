"""REST API (FastAPI) with streaming and human-in-the-loop endpoints.

Run:  uvicorn insightpilot.api:app --reload
"""
from __future__ import annotations

import json
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import __version__
from .graph import InsightPilot, mermaid

app = FastAPI(title="InsightPilot", version=__version__,
              description="Multi-agent analytics assistant over SQL and documents.")
pilot = InsightPilot()


class AskRequest(BaseModel):
    question: str
    user_id: str = "anonymous"
    thread_id: str | None = None


class ApproveRequest(BaseModel):
    thread_id: str
    approved: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "engine": pilot.engine_name, "llm": pilot.nodes.llm.name}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return pilot.ask(req.question, user_id=req.user_id, thread_id=req.thread_id)


@app.post("/approve")
def approve(req: ApproveRequest) -> dict:
    try:
        return pilot.resume(req.thread_id, req.approved)
    except KeyError as exc:
        raise HTTPException(404, "no paused run for this thread") from exc


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Server-Sent Events: one event per graph node, so a UI can show the agent's progress live."""
    thread_id = req.thread_id or uuid.uuid4().hex[:12]

    def events():
        for node, update in pilot.stream(req.question, user_id=req.user_id, thread_id=thread_id):
            payload = update if node == "__interrupt__" else {"output": update.get("trace", [{}])[0].get("output")}
            yield f"event: {node}\ndata: {json.dumps(payload, default=str)}\n\n"
        yield f"event: done\ndata: {json.dumps(pilot.state(thread_id).get('final'), default=str)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/graph", response_model=None)
def graph() -> dict:
    return {"mermaid": mermaid(pilot.settings)}
