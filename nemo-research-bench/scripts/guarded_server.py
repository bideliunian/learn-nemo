"""Guardrails proxy server.

Sits in front of the NAT agent (port 8080) and applies two NeMo Guardrails
input rails before forwarding requests:

  1. Jailbreak detection  — NIM endpoint (nemoguard-jailbreak-detect)
  2. Topic safety check   — Nemotron Nano as topic_control classifier

Blocked requests are returned to the caller with a polite refusal message
in the same format the caller expects (SSE for streaming paths, JSON otherwise)
so the UI renders it as a chat turn rather than an error dialog.
Safe requests are proxied verbatim to NAT_BACKEND_URL, including full
streaming support (text/event-stream and chunked transfer encoding).
"""

from __future__ import annotations

import json as json_mod
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from nemoguardrails import LLMRails, RailsConfig

log = logging.getLogger(__name__)

GUARDRAILS_CONFIG_DIR = Path(__file__).parent.parent / "agent" / "guardrails"
NAT_BACKEND_URL = os.environ.get("NAT_BACKEND_URL", "http://localhost:8080")

_REFUSAL_PREFIX = "I'm sorry, I can't respond to that"
# Nemotron Nano prepends <think>…</think> thinking tokens — strip before checking
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_HOP_BY_HOP = frozenset(
    {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
     "te", "trailers", "transfer-encoding", "upgrade"}
)
# Agent makes arXiv + HF searches plus multiple LLM calls; allow up to 5 minutes
_CONNECT_TIMEOUT = 10.0
_READ_TIMEOUT = 300.0

_rails: LLMRails | None = None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _rails
    config = RailsConfig.from_path(str(GUARDRAILS_CONFIG_DIR))
    _rails = LLMRails(config)
    log.info("NeMo Guardrails loaded from %s", GUARDRAILS_CONFIG_DIR)
    yield


app = FastAPI(title="Guarded NAT Proxy", lifespan=_lifespan)


def _is_refusal(text: str) -> bool:
    clean = _THINK_RE.sub("", text).strip()
    return clean.startswith(_REFUSAL_PREFIX)


def _last_user_content(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


async def _stream_and_close(
    client: httpx.AsyncClient, response: httpx.Response
) -> AsyncIterator[bytes]:
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()
        await client.aclose()


def _blocked_response(request: Request, message: str) -> StreamingResponse | JSONResponse:
    """Return a user-visible refusal in the format the caller expects.

    Streaming endpoints get an SSE envelope so the UI renders the message
    as a chat turn instead of an error dialog. All other paths get JSON.
    """
    payload = json_mod.dumps({"choices": [{"message": {"role": "assistant", "content": message}}]})
    if request.url.path.endswith("/stream"):
        body = f"data: {payload}\n\ndata: [DONE]\n\n"
        return StreamingResponse(
            content=iter([body.encode()]),
            status_code=200,
            media_type="text/event-stream",
        )
    return JSONResponse(status_code=200, content=json_mod.loads(payload))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy(request: Request, path: str) -> Any:
    body: dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        log.debug("Request body is not JSON; skipping guardrails input check")

    messages: list[dict[str, Any]] = body.get("messages", [])
    user_content = _last_user_content(messages)

    if user_content and _rails is not None:
        raw = await _rails.generate_async(messages=[{"role": "user", "content": user_content}])
        response_text = raw.get("content", "") if isinstance(raw, dict) else (raw if isinstance(raw, str) else "")
        if _is_refusal(response_text):
            return _blocked_response(request, _THINK_RE.sub("", response_text).strip())

    # Forward the request to NAT using streaming to avoid buffering issues
    target_url = f"{NAT_BACKEND_URL}/{path}"
    raw_body = await request.body()

    forward_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP and k.lower() != "host"
    }

    client = httpx.AsyncClient(timeout=httpx.Timeout(_CONNECT_TIMEOUT, read=_READ_TIMEOUT))
    upstream_req = client.build_request(
        method=request.method,
        url=target_url,
        headers=forward_headers,
        content=raw_body,
        params=dict(request.query_params),
    )
    upstream = await client.send(upstream_req, stream=True)

    # Strip headers that conflict with streaming
    response_headers = {
        k: v for k, v in upstream.headers.items()
        if k.lower() not in _HOP_BY_HOP and k.lower() != "content-length"
    }

    return StreamingResponse(
        content=_stream_and_close(client, upstream),
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )
