"""
Playwright Browser Automation Agent with HITL Guardrail (`browser_agent/agent.py`):
  - Controls headless Chromium via Playwright (`goto`, `fill`, `inner_text`, `click`)
  - Pauses via LangGraph `interrupt()` before clicking any irreversible Submit/Pay button
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from playwright.sync_api import Page


class BrowserState(TypedDict):
    url: str
    vendor: str
    amount: str
    page_summary: str
    final_status: str


def build_browser_graph(page: Page):
    """Build a LangGraph workflow controlling a live Playwright `Page`."""

    def read_and_fill_node(state: BrowserState) -> dict:
        page.goto(state["url"])
        summary = page.inner_text("h1") + " | " + page.inner_text("p")
        page.fill("#vendor-name", state["vendor"])
        page.fill("#amount", state["amount"])
        return {"page_summary": summary}

    def guarded_submit_node(state: BrowserState) -> dict:
        # Pause BEFORE clicking Submit Payment!
        decision = interrupt(
            {
                "action": "click_submit",
                "selector": "#pay-btn",
                "vendor": state["vendor"],
                "amount": state["amount"],
                "prompt": f"Approve clicking Submit Payment for {state['vendor']} (₹{state['amount']})? (yes/no)",
            }
        )
        if str(decision).strip().lower() in ("yes", "y", "approve"):
            page.click("#pay-btn")
        status_text = page.inner_text("#status-msg")
        return {"final_status": status_text}

    builder = StateGraph(BrowserState)
    builder.add_node("read_and_fill", read_and_fill_node)
    builder.add_node("guarded_submit", guarded_submit_node)
    builder.add_edge(START, "read_and_fill")
    builder.add_edge("read_and_fill", "guarded_submit")
    builder.add_edge("guarded_submit", END)
    return builder.compile(checkpointer=MemorySaver())
