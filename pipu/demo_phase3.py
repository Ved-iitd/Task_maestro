"""
Phase 3 Verification: Test Pipu's Web Search, Guardrails, and Human-in-the-Loop (interrupt) safety.

Run from anywhere:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/demo_phase3.py
"""

from pathlib import Path

try:
    from .config import configure_tracing
except ImportError:
    from config import configure_tracing

configure_tracing()

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.types import Command  # noqa: E402

try:
    from .agent import compile_persistent
    from .tools import MAX_INPUT_CHARS, sanitize_messages
except ImportError:
    from agent import compile_persistent
    from tools import MAX_INPUT_CHARS, sanitize_messages

PHASE3_DB = Path(__file__).resolve().parent / "phase3_test.db"


def main() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{PHASE3_DB}{suffix}")
        if p.exists():
            p.unlink()

    pipu, ckpt, store = compile_persistent(PHASE3_DB)
    try:
        # 1. Input guardrail check (deterministic)
        huge_msg = HumanMessage(content="x" * (MAX_INPUT_CHARS + 500))
        clipped = sanitize_messages([huge_msg])[0].content
        print("1. Input Guardrail Check:", "truncated" in clipped)
        assert "truncated" in clipped

        # Seed one disposable task directly in store
        store.put(
            ("todos", "general", "vedant"),
            "temp1234",
            {
                "task": "Temporary duplicate task to delete",
                "priority": "low",
                "status": "not started",
                "deadline": None,
                "estimated_minutes": None,
            },
        )

        # 2. HITL Test A: Request deletion -> PAUSE at interrupt() -> REJECT ("no")
        cfg_reject = {"configurable": {"thread_id": "hitl-reject", "user_id": "vedant"}}
        print("\n2. Requesting task deletion (expecting interrupt pause)...")
        pipu.invoke(
            {"messages": [HumanMessage(content="Permanently delete the task 'Temporary duplicate task to delete'.")]},
            config=cfg_reject,
        )
        snap = pipu.get_state(cfg_reject)
        assert snap.interrupts, "Expected graph to pause at interrupt() before deleting!"
        print("   Paused Payload:", snap.interrupts[0].value)

        print("   Resuming with 'no' (reject deletion)...")
        res_reject = pipu.invoke(Command(resume="no"), config=cfg_reject)
        print("   Pipu:", res_reject["messages"][-1].content)
        assert store.get(("todos", "general", "vedant"), "temp1234") is not None, "Task should NOT be deleted on 'no'!"

        # 3. HITL Test B: Request deletion -> PAUSE at interrupt() -> APPROVE ("yes")
        cfg_approve = {"configurable": {"thread_id": "hitl-approve", "user_id": "vedant"}}
        print("\n3. Requesting task deletion again and approving with 'yes'...")
        pipu.invoke(
            {"messages": [HumanMessage(content="Permanently delete task temp1234 from my list.")]},
            config=cfg_approve,
        )
        snap2 = pipu.get_state(cfg_approve)
        assert snap2.interrupts, "Expected graph to pause at interrupt()!"
        res_approve = pipu.invoke(Command(resume="yes"), config=cfg_approve)
        print("   Pipu:", res_approve["messages"][-1].content)
        assert store.get(("todos", "general", "vedant"), "temp1234") is None, "Task SHOULD be deleted on 'yes'!"

        # 4. Web Search Tool Test (Tavily)
        cfg_search = {"configurable": {"thread_id": "web-search", "user_id": "vedant"}}
        print("\n4. Testing Tavily web search tool...")
        res_search = pipu.invoke(
            {"messages": [HumanMessage(content="Search the web for what LangGraph interrupt() is used for in 2 bullet points.")]},
            config=cfg_search,
        )
        print("   Pipu:", res_search["messages"][-1].content)

        print("\n✅ ALL PHASE 3 CHECKS (Guardrails + HITL Reject/Approve + Web Search) PASSED!")
    finally:
        wait_for_all_tracers()
        store.close()
        ckpt.conn.close()


if __name__ == "__main__":
    main()
