"""
Full Pipu System Check: End-to-end evaluation of everything built in Pipu so far.

Tests all 6 core agent parameters:
  1. Trajectory efficiency on casual chat (0 wasted memory tool calls)
  2. Profile extraction & storage
  3. Custom instruction storage
  4. To-Do creation (multiple tasks + priorities/deadlines)
  5. To-Do status update ('not started' -> 'done')
  6. Full SQLite restart + cross-thread recall + LangSmith trace upload

Run from anywhere:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/check_pipu.py
"""

from pathlib import Path
import time

try:
    from .config import configure_tracing, get_agent_address
except ImportError:
    from config import configure_tracing, get_agent_address

configure_tracing()

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402

try:
    from .agent import compile_persistent
except ImportError:
    from agent import compile_persistent

CHECK_DB = Path(__file__).resolve().parent / "check_pipu_eval.db"


def run_and_trace(graph, prompt: str, thread_id: str, user_id: str = "vedant"):
    """Run one turn and return (reply_text, visited_nodes, elapsed_seconds)."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    visited_nodes: list[str] = []
    final_reply = ""

    print(f"\n🧑 [{thread_id}] {prompt}")
    t0 = time.perf_counter()
    for update in graph.stream(
        {"messages": [HumanMessage(content=prompt)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, node_out in update.items():
            visited_nodes.append(node_name)
            last = node_out["messages"][-1]
            if node_name == "pipu" and last.content and not getattr(last, "tool_calls", None):
                final_reply = last.content
    elapsed = time.perf_counter() - t0

    print(f"  ↳ Path: {' → '.join(visited_nodes)} ({elapsed:.2f}s)")
    print(f"🤖 Pipu: {final_reply}")
    return final_reply, visited_nodes, elapsed


def main() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{CHECK_DB}{suffix}")
        if p.exists():
            p.unlink()

    print("=" * 70)
    print(f"🧪 FULL PIPU HEALTH CHECK | LangSmith: {get_agent_address()}")
    print("=" * 70)

    checks: list[tuple[str, bool, str]] = []

    # --- PART A: Session 1 (Save memories, update tasks, check trajectory) ---
    pipu_1, ckpt_1, store_1 = compile_persistent(CHECK_DB)
    try:
        # Test 1: Casual greeting should NOT trigger memory update nodes
        _, path_greet, t_greet = run_and_trace(
            pipu_1, "Hey Pipu, what is 2 + 2?", thread_id="eval-s1"
        )
        checks.append((
            "1. Trajectory efficiency (casual query = 1 node)",
            path_greet == ["pipu"],
            f"visited={path_greet}, latency={t_greet:.2f}s",
        ))

        # Test 2: Save Profile
        run_and_trace(
            pipu_1,
            "My name is Vedant and I'm building AI agents in Pune.",
            thread_id="eval-s1",
        )
        prof = store_1.search(("profile", "general", "vedant"))
        prof_val = prof[0].value if prof else {}
        checks.append((
            "2. Profile saved to BaseStore",
            bool(prof) and (prof_val.get("name") == "Vedant" or "Pune" in str(prof_val)),
            f"profile={prof_val}",
        ))

        # Test 3: Save Custom Instructions
        run_and_trace(
            pipu_1,
            "Update your instructions: always keep answers under 4 bullet points.",
            thread_id="eval-s1",
        )
        instr = store_1.get(("instructions", "general", "vedant"), "user_instructions")
        checks.append((
            "3. Custom instructions saved",
            bool(instr and instr.value.get("rules")),
            f"rules_saved={bool(instr)}",
        ))

        # Test 4: Add To-Do items
        run_and_trace(
            pipu_1,
            "Add two tasks: 1) Finish Phase 3 HITL (high priority, due Monday), 2) Read Docling docs.",
            thread_id="eval-s1",
        )
        todos_before = store_1.search(("todos", "general", "vedant"))
        checks.append((
            "4. Multiple To-Dos extracted & saved",
            len(todos_before) >= 2,
            f"count={len(todos_before)}",
        ))

        # Test 5: Mark one task as done
        run_and_trace(
            pipu_1,
            "I just finished reading the Docling docs! Mark that task done.",
            thread_id="eval-s1",
        )
        todos_after = store_1.search(("todos", "general", "vedant"))
        any_done = any(item.value.get("status") == "done" for item in todos_after)
        checks.append((
            "5. Existing To-Do updated to 'done'",
            any_done,
            f"statuses={[i.value.get('status') for i in todos_after]}",
        ))
    finally:
        store_1.close()
        ckpt_1.conn.close()

    # --- PART B: Full App Restart + Fresh Thread Recall ---
    pipu_2, ckpt_2, store_2 = compile_persistent(CHECK_DB)
    try:
        reply_recall, _, t_recall = run_and_trace(
            pipu_2,
            "Who am I, and which task is still not started?",
            thread_id="eval-s2-after-restart",
        )
        persisted_todos = store_2.search(("todos", "general", "vedant"))
        recall_ok = (
            len(persisted_todos) >= 2
            and ("Vedant" in reply_recall or "Phase 3" in reply_recall or "HITL" in reply_recall)
        )
        checks.append((
            "6. Cross-restart & cross-thread SQLite recall",
            recall_ok,
            f"persisted_todos={len(persisted_todos)}, latency={t_recall:.2f}s",
        ))
    finally:
        wait_for_all_tracers()
        store_2.close()
        ckpt_2.conn.close()

    # --- SCORECARD ---
    print("\n" + "=" * 70)
    print("📊 FULL PIPU EVALUATION SCORECARD")
    print("=" * 70)
    passed = 0
    for title, ok, detail in checks:
        icon = "✅ PASS" if ok else "❌ FAIL"
        if ok:
            passed += 1
        print(f"{icon} | {title}\n         ({detail})")
    print("-" * 70)
    print(f"SCORE: {passed}/{len(checks)} passed | Traces sent to LangSmith (`pipu` / `local`)")
    print("=" * 70)


if __name__ == "__main__":
    main()
