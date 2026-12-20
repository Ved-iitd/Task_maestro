"""
Phase 4 Verification: Test Pipu's Agentic RAG (Hybrid Notes Search + Relevance Grader + Web Fallback).

Run from anywhere:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/demo_phase4.py
"""

from pathlib import Path

try:
    from .config import configure_tracing
except ImportError:
    from config import configure_tracing

configure_tracing()

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402

try:
    from .agent import compile_persistent
    from .rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
except ImportError:
    from agent import compile_persistent
    from rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase

PHASE4_DB = Path(__file__).resolve().parent / "phase4_test.db"


def main() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{PHASE4_DB}{suffix}")
        if p.exists():
            p.unlink()

    kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
    print(f"1. Indexed {len(kb.list_note_files())} note files ({len(kb.chunks)} chunks) from {DEFAULT_NOTES_DIR}")
    hits = kb.retrieve("MAX_TOOL_HOPS_PER_TURN guardrail", k=2)
    assert hits and "pipu_architecture.md" in hits[0].source
    print(f"   Top Hybrid Hit: {hits[0].source} (score={hits[0].score})")

    pipu, ckpt, store = compile_persistent(PHASE4_DB)
    try:
        # 2. Local Notes Hit: Answer grounded in pipu/notes/pipu_architecture.md
        print("\n2. Asking about Pipu's architecture notes (expecting LOCAL NOTES match)...")
        cfg1 = {"configurable": {"thread_id": "rag-local", "user_id": "vedant"}}
        res1 = pipu.invoke(
            {"messages": [HumanMessage(content="Check my notes: what is MAX_TOOL_HOPS_PER_TURN set to in Pipu's guardrails?")]},
            config=cfg1,
        )
        print("   Pipu:", res1["messages"][-1].content)
        assert "4" in res1["messages"][-1].content

        # 3. Unrelated Question via notes: Grader rejects local chunks -> Automatic Web Fallback!
        print("\n3. Asking my notes an unrelated question (expecting Grader -> WEB FALLBACK)...")
        cfg2 = {"configurable": {"thread_id": "rag-fallback", "user_id": "vedant"}}
        res2 = pipu.invoke(
            {"messages": [HumanMessage(content="Look up in my notes who created the Python programming language; fall back if not in my notes.")]},
            config=cfg2,
        )
        print("   Pipu:", res2["messages"][-1].content)
        assert "Guido" in res2["messages"][-1].content

        print("\n✅ ALL PHASE 4 AGENTIC RAG CHECKS PASSED!")
    finally:
        wait_for_all_tracers()
        store.close()
        ckpt.conn.close()


if __name__ == "__main__":
    main()
