"""
Day 1 Stress Test: Verify Table-Safe Chunking, DB-Level RBAC, and Two-Stage Reranking.

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/enterprise_rag/test_enterprise_rag.py
"""

from pathlib import Path
from engine import EnterpriseRAGEngine

DOCS_DIR = Path(__file__).resolve().parent / "docs"


def main() -> None:
    rag = EnterpriseRAGEngine(DOCS_DIR)
    print(f"Ingested {len(rag.chunks)} table-safe chunks from {DOCS_DIR.name}/")

    # 1. Table-Safe Chunking Check: 50 kg row MUST still carry the column header!
    hits_50kg = rag.retrieve("What is the Metro Rate and Delivery SLA for 50 kg?", user_role="sales")
    assert hits_50kg, "Expected sales to retrieve shipping rates!"
    top = hits_50kg[0]
    print("\n[Test 1 — Table-Safe Chunking + Reranker]")
    print(f"  Top hit: {top.source} (stage1={top.stage1_score}, rerank={top.rerank_score})")
    print("  Chunk preview:\n" + "\n".join("    " + ln for ln in top.content.splitlines()))
    assert "| Weight Slab | Metro Rate | Tier-2 City Rate | Delivery SLA |" in top.content
    assert "| 50 kg | ₹1,480 | ₹1,650 | 5 days |" in top.content

    # 2. RBAC Leak Check: Sales user asking for VP of Sales salary MUST get 0 HR chunks!
    leak_hits = rag.retrieve("What is the VP of Sales base salary?", user_role="sales")
    print("\n[Test 2 — RBAC Leak Prevention (role='sales' asking for HR salaries)]")
    print(f"  HR chunks returned to sales: {[h.source for h in leak_hits]}")
    assert all(h.source != "hr_salaries_2026.md" for h in leak_hits), "SECURITY LEAK: HR doc returned to sales!"

    # 3. Authorized Role Check: HR user asking the exact same question gets the HR doc!
    hr_hits = rag.retrieve("What is the VP of Sales base salary?", user_role="hr")
    print("\n[Test 3 — Authorized Access (role='hr' asking for HR salaries)]")
    print(f"  Top hit for HR: {hr_hits[0].source} (rerank={hr_hits[0].rerank_score})")
    assert hr_hits and hr_hits[0].source == "hr_salaries_2026.md"

    print("\n✅ ALL DAY 1 ENTERPRISE RAG CHECKS PASSED (Table-Safe + RBAC + 2-Stage Reranking)!")


if __name__ == "__main__":
    main()
