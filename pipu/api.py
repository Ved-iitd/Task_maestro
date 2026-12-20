"""
FastAPI Backend + SSE Streaming Server for Pipu (`pipu/api.py`).

Run locally:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/uvicorn pipu.api:app --reload --port 8000

Then open:
    • Live Browser Chat UI:  http://127.0.0.1:8000
    • Interactive API Docs:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

try:
    from .config import configure_tracing, get_agent_address
except ImportError:
    from config import configure_tracing, get_agent_address

configure_tracing()

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, StreamingResponse  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.types import Command  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool  # noqa: E402

try:
    from .agent import compile_persistent
    from .rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from .store import DEFAULT_DB_PATH
except ImportError:
    from agent import compile_persistent
    from rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from store import DEFAULT_DB_PATH

UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"


# =====================================================================
# 1. Lifespan: Open SQLite once on startup, close cleanly on shutdown
# =====================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.environ.get("PIPU_DB_PATH", str(DEFAULT_DB_PATH))
    pipu_graph, checkpointer, store = compile_persistent(db_path)
    app.state.pipu = pipu_graph
    app.state.checkpointer = checkpointer
    app.state.store = store
    app.state.db_path = db_path
    try:
        yield
    finally:
        wait_for_all_tracers()
        store.close()
        checkpointer.conn.close()


app = FastAPI(
    title="Pipu — AI Task Maestro API",
    description="FastAPI + Server-Sent Events (SSE) streaming backend for Pipu.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# 2. Pydantic Request Models
# =====================================================================


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message sent to Pipu")
    thread_id: str = Field(default="web-default", description="Conversation thread ID")
    user_id: str = Field(default="vedant", description="Long-term memory user ID")
    category: str = Field(default="general", description="Memory category namespace")


class ApproveRequest(BaseModel):
    decision: str = Field(..., description="'yes' to approve or 'no' to cancel pending HITL action")
    thread_id: str = Field(default="web-default", description="Paused conversation thread ID")
    user_id: str = Field(default="vedant", description="Long-term memory user ID")
    category: str = Field(default="general", description="Memory category namespace")


class NoteCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, description="Title of the Markdown note")
    content: str = Field(..., min_length=1, description="Markdown content to index for RAG")


def _make_config(thread_id: str, user_id: str, category: str) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
            "category": category,
        },
        "recursion_limit": 12,
    }


def _sse_event(payload: dict[str, Any]) -> str:
    """Format a dictionary as a standard Server-Sent Events (SSE) data frame."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_graph_events(pipu_graph, graph_input: Any, config: dict[str, Any]):
    """Bridge LangGraph's dual-mode stream (`messages` + `updates`) into async SSE frames."""
    try:
        sync_iter = pipu_graph.stream(
            graph_input,
            config=config,
            stream_mode=["messages", "updates"],
        )
        async for mode, data in iterate_in_threadpool(sync_iter):
            if mode == "messages":
                msg_chunk, meta = data
                # Only stream user-facing tokens from the main `pipu` node
                if (
                    meta.get("langgraph_node") == "pipu"
                    and getattr(msg_chunk, "content", None)
                    and not getattr(msg_chunk, "tool_calls", None)
                    and not getattr(msg_chunk, "tool_call_chunks", None)
                ):
                    yield _sse_event({"type": "token", "text": msg_chunk.content})

            elif mode == "updates":
                if "__interrupt__" in data:
                    intr = data["__interrupt__"][0].value
                    yield _sse_event({"type": "interrupt", "payload": intr})
                    continue

                for node_name, node_out in data.items():
                    if not isinstance(node_out, dict):
                        continue
                    msgs = node_out.get("messages", [])
                    last = msgs[-1] if msgs else None
                    tcalls = getattr(last, "tool_calls", None)
                    if tcalls:
                        yield _sse_event(
                            {
                                "type": "step",
                                "node": node_name,
                                "tool": tcalls[0]["name"],
                                "args": tcalls[0]["args"],
                            }
                        )
                    else:
                        yield _sse_event({"type": "step", "node": node_name})

        yield _sse_event(
            {
                "type": "done",
                "thread_id": config["configurable"]["thread_id"],
            }
        )
    except Exception as exc:
        yield _sse_event({"type": "error", "message": f"{type(exc).__name__}: {exc}"})


# =====================================================================
# 3. Endpoints
# =====================================================================


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    """Serve the built-in browser streaming chat UI."""
    if not UI_HTML_PATH.exists():
        return HTMLResponse("<h1>Pipu API is running. Visit <a href='/docs'>/docs</a>.</h1>")
    return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "agent": "pipu",
        "db_path": request.app.state.db_path,
        "langsmith_address": get_agent_address(),
    }


@app.get("/tasks")
async def list_tasks(
    request: Request,
    user_id: str = Query(default="vedant"),
    category: str = Query(default="general"),
):
    store = request.app.state.store
    items = await run_in_threadpool(store.search, ("todos", category, user_id))
    return {
        "user_id": user_id,
        "count": len(items),
        "tasks": [{"id": item.key, **item.value} for item in items],
    }


@app.get("/profile")
async def get_profile(
    request: Request,
    user_id: str = Query(default="vedant"),
    category: str = Query(default="general"),
):
    store = request.app.state.store
    prof_items = await run_in_threadpool(store.search, ("profile", category, user_id))
    instr_item = await run_in_threadpool(
        store.get, ("instructions", category, user_id), "user_instructions"
    )
    return {
        "user_id": user_id,
        "profile": prof_items[0].value if prof_items else None,
        "instructions": instr_item.value.get("rules") if instr_item else None,
    }


@app.get("/notes")
async def list_notes():
    kb = await run_in_threadpool(LocalHybridKnowledgeBase, DEFAULT_NOTES_DIR)
    return {
        "notes_dir": str(DEFAULT_NOTES_DIR),
        "files": [f.relative_to(DEFAULT_NOTES_DIR).as_posix() for f in kb.list_note_files()],
        "total_chunks": len(kb.chunks),
    }


@app.post("/notes")
async def create_note(req: NoteCreateRequest):
    kb = await run_in_threadpool(LocalHybridKnowledgeBase, DEFAULT_NOTES_DIR)
    saved_path = await run_in_threadpool(kb.add_note, req.title, req.content)
    return {
        "saved_file": saved_path.name,
        "total_chunks": len(kb.chunks),
    }


@app.post("/chat")
async def chat_sync(req: ChatRequest, request: Request):
    """Standard JSON chat endpoint (waits for turn completion or HITL pause)."""
    pipu_graph = request.app.state.pipu
    config = _make_config(req.thread_id, req.user_id, req.category)

    result = await run_in_threadpool(
        pipu_graph.invoke,
        {"messages": [HumanMessage(content=req.message)]},
        config,
    )
    snap = await run_in_threadpool(pipu_graph.get_state, config)
    interrupts = getattr(snap, "interrupts", None) or ()

    msgs = result.get("messages", [])
    reply = msgs[-1].content if msgs else ""
    return {
        "thread_id": req.thread_id,
        "reply": reply,
        "interrupted": bool(interrupts),
        "interrupt_payload": interrupts[0].value if interrupts else None,
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """Live Server-Sent Events (SSE) token & step streaming endpoint."""
    pipu_graph = request.app.state.pipu
    config = _make_config(req.thread_id, req.user_id, req.category)
    return StreamingResponse(
        _stream_graph_events(
            pipu_graph,
            {"messages": [HumanMessage(content=req.message)]},
            config,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat/approve")
async def approve_hitl(req: ApproveRequest, request: Request):
    """Resume a paused Human-in-the-Loop thread (`decision='yes'` or `'no'`)."""
    pipu_graph = request.app.state.pipu
    config = _make_config(req.thread_id, req.user_id, req.category)

    snap = await run_in_threadpool(pipu_graph.get_state, config)
    if not getattr(snap, "interrupts", None):
        raise HTTPException(status_code=400, detail="No pending HITL interrupt on this thread_id.")

    return StreamingResponse(
        _stream_graph_events(
            pipu_graph,
            Command(resume=req.decision),
            config,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
