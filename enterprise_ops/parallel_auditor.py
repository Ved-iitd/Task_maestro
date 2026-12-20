"""
Parallel Multi-Agent Contract Auditor (Session 1 — Block 1):
  1. LangGraph `Send()` Map-Reduce parallelism (fans out 3 specialist workers simultaneously)
  2. `Annotated[list[dict], operator.add]` reducer to merge parallel outputs safely
  3. Smart Model Routing (`fast` tier for planning/extraction, `strong` tier for final synthesis)
"""

from __future__ import annotations

import operator
import os
import time
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_routed_model(tier: str = "fast") -> ChatOpenAI:
    """Route simple/parallel extraction to `fast` tier and complex synthesis to `strong` tier."""
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    default_model = os.environ.get("DEFAULT_MODEL", "qwen/qwen3.8-27b")

    if tier == "fast":
        model = os.environ.get("FAST_MODEL", default_model)
        max_tokens = 256
    else:
        model = os.environ.get("STRONG_MODEL", default_model)
        max_tokens = 512

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_tokens=max_tokens,
        max_retries=4,
    )


class AuditState(TypedDict):
    contract_text: str
    # Reducer: parallel workers append their findings simultaneously without overwriting!
    findings: Annotated[list[dict], operator.add]
    final_report: str


class WorkerInput(TypedDict):
    focus_area: str
    contract_text: str


FOCUS_AREAS = [
    "Pricing, Hidden Fees & Late Penalties",
    "Legal Liability, Indemnification & Termination",
    "Data Privacy, PII & Security Compliance",
]


def planner_fan_out(state: AuditState) -> list[Send]:
    """Dispatch all 3 specialist audit workers in parallel using LangGraph Send()."""
    return [
        Send("audit_worker", {"focus_area": area, "contract_text": state["contract_text"]})
        for area in FOCUS_AREAS
    ]


def audit_worker(state: WorkerInput) -> dict:
    """Specialist worker node (runs in parallel for each focus_area)."""
    area = state["focus_area"]
    t0 = time.perf_counter()

    if os.environ.get("AUDIT_OFFLINE_MOCK") == "1":
        time.sleep(0.25)  # Simulate 250ms network latency per worker
        summary = f"[Offline Mock] Checked '{area}': found 1 clause requiring review."
        tier_used = "fast (mock)"
    else:
        llm = get_routed_model(tier="fast")
        resp = llm.invoke(
            [
                SystemMessage(
                    content=f"You are a strict enterprise auditor focusing ONLY on: {area}. "
                    "Return 2 concise bullet points of risks or key terms."
                ),
                HumanMessage(content=state["contract_text"]),
            ]
        )
        summary = resp.content
        tier_used = "fast"

    return {
        "findings": [
            {
                "focus_area": area,
                "tier": tier_used,
                "latency_sec": round(time.perf_counter() - t0, 3),
                "summary": summary,
            }
        ]
    }


def synthesizer_node(state: AuditState) -> dict:
    """Merge all parallel findings into one executive risk report using the `strong` model tier."""
    combined = "\n\n".join(
        f"### {f['focus_area']}\n{f['summary']}" for f in state["findings"]
    )

    if os.environ.get("AUDIT_OFFLINE_MOCK") == "1":
        report = f"# Executive Contract Audit ({len(state['findings'])} parallel tracks)\n\n{combined}"
    else:
        llm = get_routed_model(tier="strong")
        resp = llm.invoke(
            [
                SystemMessage(
                    content="You are a Chief Legal & Ops Officer. Synthesize these 3 parallel audit reports "
                    "into a crisp executive summary with an overall Go / Review / Reject recommendation."
                ),
                HumanMessage(content=combined),
            ]
        )
        report = resp.content

    return {"final_report": report}


def build_auditor_graph():
    builder = StateGraph(AuditState)
    builder.add_node("audit_worker", audit_worker)
    builder.add_node("synthesizer", synthesizer_node)

    builder.add_conditional_edges(START, planner_fan_out, ["audit_worker"])
    builder.add_edge("audit_worker", "synthesizer")
    builder.add_edge("synthesizer", END)
    return builder.compile()
