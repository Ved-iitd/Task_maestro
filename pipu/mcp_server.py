"""
Pipu MCP Server (`pipu/mcp_server.py`) — Model Context Protocol (MCP v2 SDK).

Exposes Pipu's SQLite To-Do memory, Profile, and Hybrid RAG Notes to ANY MCP-compatible
AI client (Antigravity, Claude Desktop, Cursor, or custom MCP agents) using MCP's
three core primitives:
  1. @mcp.tool()     — Executable actions (list/add/update tasks, search/save RAG notes)
  2. @mcp.resource() — Read-only data URIs (`pipu://profile/{user_id}`)
  3. @mcp.prompt()   — Reusable workflow prompt templates (`daily_standup`)

Run over stdio (standard for local IDE / Desktop AI clients):
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/mcp_server.py

Or run over Streamable HTTP (port 8001):
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/mcp_server.py --http
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer

try:
    from .rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from .schemas import ToDoItem
    from .store import DEFAULT_DB_PATH, SqliteStore
except ImportError:
    from rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from schemas import ToDoItem
    from store import DEFAULT_DB_PATH, SqliteStore


mcp = MCPServer(
    name="pipu-mcp",
    title="Pipu Personal Memory & RAG MCP Server",
    description="Access Vedant's persistent SQLite To-Do list, user profile, and personal RAG notes.",
    version="1.0.0",
)


def _open_store() -> SqliteStore:
    db_path = os.environ.get("PIPU_DB_PATH", str(DEFAULT_DB_PATH))
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteStore(conn)


# =====================================================================
# 1. MCP TOOLS (@mcp.tool) — Actions the AI model can call
# =====================================================================


@mcp.tool()
def list_tasks(
    user_id: str = "vedant",
    status_filter: Literal["all", "not started", "in progress", "done"] = "all",
    category: str = "general",
) -> str:
    """List saved To-Do tasks from Pipu's SQLite memory, optionally filtered by status."""
    store = _open_store()
    try:
        items = store.search(("todos", category, user_id))
        tasks = [
            {"id": item.key, **item.value}
            for item in items
            if status_filter == "all" or item.value.get("status") == status_filter
        ]
        return json.dumps({"count": len(tasks), "tasks": tasks}, indent=2)
    finally:
        store.close()


@mcp.tool()
def add_task(
    task: str,
    priority: Literal["low", "medium", "high"] = "medium",
    deadline: Optional[str] = None,
    estimated_minutes: Optional[int] = None,
    user_id: str = "vedant",
    category: str = "general",
) -> str:
    """Add a new structured To-Do item to Pipu's persistent SQLite database."""
    validated = ToDoItem(
        task=task,
        priority=priority,
        status="not started",
        deadline=deadline,
        estimated_minutes=estimated_minutes,
    )
    task_id = uuid.uuid4().hex[:8]
    store = _open_store()
    try:
        payload = validated.model_dump(mode="json")
        store.put(("todos", category, user_id), task_id, payload)
        return json.dumps({"status": "created", "id": task_id, "item": payload}, indent=2)
    finally:
        store.close()


@mcp.tool()
def update_task_status(
    task_id: str,
    status: Literal["not started", "in progress", "done"],
    user_id: str = "vedant",
    category: str = "general",
) -> str:
    """Update the completion status of an existing task by its 8-character ID."""
    store = _open_store()
    try:
        existing = store.get(("todos", category, user_id), task_id)
        if existing is None:
            return json.dumps({"error": f"Task ID '{task_id}' not found."})
        updated = dict(existing.value)
        updated["status"] = status
        store.put(("todos", category, user_id), task_id, updated)
        return json.dumps({"status": "updated", "id": task_id, "item": updated}, indent=2)
    finally:
        store.close()


@mcp.tool()
def search_personal_notes(query: str, k: int = 3) -> str:
    """Hybrid search (SQLite FTS5 BM25 + NumPy TF-IDF cosine) over local Markdown study notes."""
    kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
    hits = kb.retrieve(query, k=k)
    if not hits:
        return "No matching personal notes found."
    return "\n\n".join(
        f"[Source: {h.source} | score={h.score}]\n{h.content}" for h in hits
    )


@mcp.tool()
def save_personal_note(title: str, content: str) -> str:
    """Save and index a new Markdown note into Pipu's local RAG knowledge base."""
    kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
    saved_path = kb.add_note(title, content)
    return json.dumps(
        {
            "status": "indexed",
            "file": saved_path.name,
            "total_chunks": len(kb.chunks),
        }
    )


# =====================================================================
# 2. MCP RESOURCE (@mcp.resource) — Read-only context URI
# =====================================================================


@mcp.resource("pipu://profile/{user_id}")
def read_user_profile(user_id: str) -> str:
    """Read the user's saved Profile and Custom Instructions as a structured JSON resource."""
    store = _open_store()
    try:
        prof = store.search(("profile", "general", user_id))
        instr = store.get(("instructions", "general", user_id), "user_instructions")
        return json.dumps(
            {
                "user_id": user_id,
                "profile": prof[0].value if prof else None,
                "instructions": instr.value.get("rules") if instr else None,
            },
            indent=2,
        )
    finally:
        store.close()


# =====================================================================
# 3. MCP PROMPT (@mcp.prompt) — Reusable workflow prompt template
# =====================================================================


@mcp.prompt()
def daily_standup(user_id: str = "vedant") -> str:
    """Generate a focused daily standup prompt pre-populated with open SQLite tasks."""
    tasks_json = list_tasks(user_id=user_id, status_filter="not started")
    return (
        f"Review {user_id}'s open tasks below and propose a prioritized 3-step plan for today:\n\n"
        f"{tasks_json}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pipu MCP Server")
    parser.add_argument(
        "--http",
        action="store_true",
        help="Run over Streamable HTTP instead of default stdio transport",
    )
    args = parser.parse_args()
    mcp.run(transport="streamable-http" if args.http else "stdio")
