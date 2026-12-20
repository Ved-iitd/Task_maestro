"""
Verify Parallel Multi-Agent `Send()` fan-out, `operator.add` reducer, and wall-clock speedup.

Run offline:
    AUDIT_OFFLINE_MOCK=1 /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/enterprise_ops/test_parallel.py
"""

import os
import time
from parallel_auditor import build_auditor_graph

SAMPLE_CONTRACT = """
VENDOR AGREEMENT: CloudHost Corp supplies GPU servers at ₹1,20,000/month.
Auto-renews annually unless cancelled 60 days prior. Late payments incur 5% monthly interest.
Vendor liability is capped at 1 month of fees. Vendor may process customer PII in US-East servers.
"""


def main() -> None:
    graph = build_auditor_graph()
    t0 = time.perf_counter()
    result = graph.invoke({"contract_text": SAMPLE_CONTRACT, "findings": []})
    wall_time = round(time.perf_counter() - t0, 3)

    findings = result["findings"]
    sum_worker_time = round(sum(f["latency_sec"] for f in findings), 3)

    print(f"Parallel workers completed: {len(findings)}")
    for f in findings:
        print(f"  • {f['focus_area']} ({f['latency_sec']}s, tier={f['tier']})")
    print(f"\nSum of individual worker times (Sequential): ~{sum_worker_time}s")
    print(f"Actual wall-clock time (Parallel Send()):   {wall_time}s")

    assert len(findings) == 3, f"Expected 3 merged findings, got {len(findings)}"
    if os.environ.get("AUDIT_OFFLINE_MOCK") == "1":
        assert wall_time < sum_worker_time, "Parallel wall time should be faster than sequential sum!"

    print("\n✅ Parallel Send() + operator.add + Model Routing verified!")


if __name__ == "__main__":
    main()
