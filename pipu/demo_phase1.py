"""
Phase 1 Demo: Verify Pipu's cross-thread long-term memory (Profile, ToDos, Instructions).

Run from repo root:
    ./lc-academy-env/bin/python pipu/demo_phase1.py
"""

import os
from config import configure_tracing, get_agent_address

configure_tracing()

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402

from agent import compile_local  # noqa: E402


def chat(graph, user_text: str, thread_id: str, user_id: str = "vedant"):
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    print(f"\n[Thread: {thread_id}] User: {user_text}")
    result = graph.invoke({"messages": [HumanMessage(content=user_text)]}, config=config)
    print(f"Pipu: {result['messages'][-1].content}")


def main():
    has_ls_key = bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY"))
    print(
        f"LangSmith Tracing: {os.environ.get('LANGSMITH_TRACING')} | "
        f"Endpoint: {os.environ.get('LANGSMITH_ENDPOINT')} | "
        f"Address: {get_agent_address()} | "
        f"API Key Set: {has_ls_key}"
    )

    store = InMemoryStore()
    checkpointer = MemorySaver()
    pipu = compile_local(checkpointer=checkpointer, store=store)

    # Session 1: Introduce profile + add tasks + set style preference
    chat(pipu, "Hi Pipu! I'm Vedant, learning LangGraph & RAG. Always reply in concise bullet points.", thread_id="session-1")
    chat(pipu, "Add a high priority task to build RAG evals by Friday, and remind me to push my GitHub repo.", thread_id="session-1")

    # Session 2: Brand new thread_id — proves cross-thread long-term memory works!
    chat(pipu, "Hey Pipu, what do you know about me and what are my open tasks?", thread_id="session-2")

    # Inspect raw store contents
    print("\n--- Stored Long-Term Memories ---")
    for ns in [("profile", "general", "vedant"), ("todos", "general", "vedant"), ("instructions", "general", "vedant")]:
        items = store.search(ns)
        print(f"{ns}: {[item.value for item in items]}")

    # Ensure background LangSmith trace batches finish uploading before script exits
    wait_for_all_tracers()
    print("\n✅ Traces flushed to LangSmith!")


if __name__ == "__main__":
    main()
