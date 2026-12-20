"""
Pattern 1 — Evaluator-Optimizer (Actor <-> Critic) Loop (`agentic_patterns/evaluator_optimizer.py`):
  - Actor drafts a SQL query
  - Critic grades it against a strict rubric (Read-only, LIMIT clause, NULL safety)
  - Loops back with specific feedback until PASS or `revisions >= max_revisions`

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/agentic_patterns/evaluator_optimizer.py
"""

from __future__ import annotations

import os
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class CriticState(TypedDict):
    task: str
    draft_sql: str
    critique: str
    passed: bool
    revisions: int
    max_revisions: int


def actor_node(state: CriticState) -> dict:
    """Draft or revise the SQL query based on Critic feedback."""
    rev = state["revisions"] + 1
    critique = state.get("critique", "")

    if os.environ.get("USE_LIVE_LLM") == "1":
        from pipu.config import get_llm
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = get_llm(temperature=0, max_tokens=256)
        prompt = f"Task: {state['task']}\nPrevious draft: {state.get('draft_sql', '')}\nCritic feedback: {critique}"
        sql = llm.invoke([SystemMessage(content="Return ONLY the SQL query."), HumanMessage(content=prompt)]).content
    else:
        # Simulated 2-step improvement: Draft 1 misses LIMIT & NULL check; Draft 2 fixes both!
        if rev == 1:
            sql = "SELECT user_id, SUM(amount) FROM orders GROUP BY user_id;"
        else:
            sql = "SELECT user_id, COALESCE(SUM(amount), 0) AS total FROM orders GROUP BY user_id LIMIT 100;"

    print(f"  [Actor | rev={rev}] Drafted: {sql}")
    return {"draft_sql": sql, "revisions": rev}


def critic_node(state: CriticState) -> dict:
    """Deterministic + Rubric Critic checking SQL safety and completeness."""
    sql = state["draft_sql"].upper()
    issues = []

    if any(bad in sql for bad in ("DROP ", "DELETE ", "UPDATE ")):
        issues.append("Query must be read-only (SELECT only).")
    if "LIMIT " not in sql:
        issues.append("Missing LIMIT clause (risk of full-table dump).")
    if "COALESCE" not in sql and "IS NOT NULL" not in sql:
        issues.append("Missing NULL handling (COALESCE or IS NOT NULL).")

    if not issues:
        print("  [Critic] ✅ PASS — All rubric checks satisfied!")
        return {"passed": True, "critique": "PASS"}

    feedback = " | ".join(issues)
    print(f"  [Critic] ❌ FAIL — {feedback}")
    return {"passed": False, "critique": feedback}


def route_critic(state: CriticState) -> Literal[END, "actor"]:
    if state["passed"] or state["revisions"] >= state["max_revisions"]:
        return END
    return "actor"


def build_evaluator_optimizer():
    builder = StateGraph(CriticState)
    builder.add_node("actor", actor_node)
    builder.add_node("critic", critic_node)

    builder.add_edge(START, "actor")
    builder.add_edge("actor", "critic")
    builder.add_conditional_edges("critic", route_critic)
    return builder.compile()


def main() -> None:
    graph = build_evaluator_optimizer()
    print("Running Evaluator-Optimizer (Actor <-> Critic) Loop...\n")
    out = graph.invoke(
        {
            "task": "Total order amount per user",
            "draft_sql": "",
            "critique": "",
            "passed": False,
            "revisions": 0,
            "max_revisions": 3,
        }
    )
    print(f"\nFinal SQL (after {out['revisions']} revision(s)): {out['draft_sql']}")
    assert out["passed"] is True and out["revisions"] == 2
    print("✅ Evaluator-Optimizer Pattern verified!")


if __name__ == "__main__":
    main()
