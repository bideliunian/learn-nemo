"""FastAPI chatbot server — multi-tenant guardrail over LangGraph."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Multi-Tenant Guardrail")

_BLOCKED_PREFIX = "I'm sorry"

# Lazy singleton — built on first /chat request so imports stay fast.
_graph_instance = None


def _graph():
    global _graph_instance
    if _graph_instance is None:
        from integrations.langgraph import build_graph

        _graph_instance = build_graph()
    return _graph_instance


class ChatRequest(BaseModel):
    message: str
    org_id: str = "org-a"
    session_id: str = "default"


class ChatResponse(BaseModel):
    response: str
    blocked: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    result = await _graph().ainvoke(
        {"messages": [{"role": "user", "content": req.message}], "org_id": req.org_id},
        config={"configurable": {"thread_id": req.session_id}},
    )
    response = result["messages"][-1].content
    return ChatResponse(response=response, blocked=response.startswith(_BLOCKED_PREFIX))
