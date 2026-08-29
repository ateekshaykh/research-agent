"""
FastAPI frontend for the Research Assistant Agent.

Run with:
    uvicorn app:app --reload

Serves a single-page UI at "/" and streams the agent's progress (tool
calls, tool results, and the final report) to the browser over
Server-Sent Events at POST /api/research.
"""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import MAX_ITERATIONS_DEFAULT, run_agent_stream

app = FastAPI(title="Research Assistant Agent")

INDEX_HTML = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    max_iterations: int = Field(default=MAX_ITERATIONS_DEFAULT, ge=1, le=20)


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/api/research")
def research(req: ResearchRequest):
    def event_stream():
        try:
            for event in run_agent_stream(req.question, max_iterations=req.max_iterations):
                yield _sse(event)
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
