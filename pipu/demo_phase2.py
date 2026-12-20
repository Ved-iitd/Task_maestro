"""
Phase 2 Verification: Test Pipu's LangGraph + Persistent SQLite Storage across restarts.

Run from anywhere:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/demo_phase2.py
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
except ImportError:
    from agent import compile_persistent

TEST_DB = Path(__file__).resolve().parent / "phase2_test.db"


def stream_turn(graph, text: str, thread_id: str, user_id: str = "vedant") -> str:
    """Run one LangGraph turn with stream_mode='updates' so every node step is visible."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    print(f"\n[Thread: {thread_id}] User: {text}")

    final_reply = ""
    for update in graph.stream(
        {"messages": [HumanMessage(content=text)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, node_out in update.items():
            last = node_out["messages"][-1]
            tool_calls = getattr(last, "tool_calls", None)
            if tool_calls:
                print(f"  ↳ Node [{node_name}] called tool: {tool_calls[0]['name']}({tool_calls[0]['args']})")
            else:
                print(f"  ↳ Node [{node_name}] finished")
            if node_name == "pipu" and last.content and not tool_calls:
                final_reply = last.content

    print(f"Pipu: {final_reply}")
    return final_reply


def main() -> None:
    # Start with a clean test DB file so every test run is repeatable
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{TEST_DB}{suffix}")
        if p.exists():
            p.unlink()

    print("=" * 65)
    print("STEP 1: First App Run — Save task to SQLite & close connections")
    print("=" * 65)
    pipu_1, ckpt_1, store_1 = compile_persistent(TEST_DB)
    try:
        stream_turn(
            pipu_1,
            "Add a high priority task: Review Phase 2 SQLite checkpointer by Sunday.",
            thread_id="run1-thread",
        )
    finally:
        # Simulate closing the app completely
        store_1.close()
        ckpt_1.conn.close()
    print("\n🔒 App closed. All in-memory objects destroyed.")

    print("\n" + "=" * 65)
    print("STEP 2: Second App Run — Reopen SQLite on a NEW thread & recall")
    print("=" * 65)
    pipu_2, ckpt_2, store_2 = compile_persistent(TEST_DB)
    try:
        # Ground-truth check 1: Did short-term thread checkpoint survive on disk?
        old_state = pipu_2.get_state({"configurable": {"thread_id": "run1-thread"}})
        saved_msg_count = len(old_state.values.get("messages", []))

        # Ground-truth check 2: Did long-term BaseStore todos survive on disk?
        saved_todos = store_2.search(("todos", "general", "vedant"))

        # Live recall on a brand-new thread_id
        stream_turn(
            pipu_2,
            "What open tasks do I have right now?",
            thread_id="run2-fresh-thread",
        )

        print("\n" + "=" * 65)
        print("📊 PHASE 2 SCORECARD (Ground-Truth Checks)")
        print("=" * 65)
        print(f"1. SQLite file created on disk ({TEST_DB.name}): {TEST_DB.exists()}")
        print(f"2. Thread 'run1-thread' messages restored from SqliteSaver: {saved_msg_count} messages")
        print(f"3. Long-term To-Dos restored from SqliteStore: {len(saved_todos)} item(s)")
        for item in saved_todos:
            print(f"   • [{item.key}] {item.value}")

        assert TEST_DB.exists(), "SQLite DB file missing!"
        assert saved_msg_count >= 2, "Short-term checkpoint did not persist!"
        assert len(saved_todos) >= 1, "Long-term BaseStore To-Do did not persist!"
        print("\n✅ ALL PHASE 2 CHECKS PASSED!")
    finally:
        wait_for_all_tracers()
        store_2.close()
        ckpt_2.conn.close()


if __name__ == "__main__":
    main()
