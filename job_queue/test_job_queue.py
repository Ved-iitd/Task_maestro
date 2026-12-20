"""
Verify Durable Job Queue, Automatic Retry, and FastAPI Status Polling.

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/job_queue/test_job_queue.py
"""

import tempfile
from pathlib import Path
from fastapi.testclient import TestClient

from worker_queue import DurableJobQueue, create_queue_app


def flaky_worker(task_type: str, payload: dict, attempt: int) -> dict:
    """Simulates a crash on Attempt 1, then succeeds on Attempt 2."""
    if attempt == 1:
        raise ConnectionError("Transient network timeout on attempt 1")
    return {"audited_docs": payload["doc_count"], "batch": payload["batch_name"], "ok": True}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        q = DurableJobQueue(Path(tmp) / "test_jobs.db")
        app = create_queue_app(q)

        with TestClient(app) as client:
            # 1. Enqueue returns 202 Accepted immediately
            r_post = client.post("/jobs/audit", json={"batch_name": "Q4_Invoices", "doc_count": 50})
            assert r_post.status_code == 202
            job_id = r_post.json()["job_id"]
            print("1. Enqueued immediately (202):", r_post.json())

            # 2. Worker Attempt 1 fails -> automatically re-queued
            q.process_next(flaky_worker)
            j1 = client.get(f"/jobs/{job_id}").json()
            print("2. After Attempt 1 crash:", j1["status"], "| error:", j1["error"])
            assert j1["status"] == "queued" and j1["attempts"] == 1

            # 3. Worker Attempt 2 succeeds -> status='completed'
            q.process_next(flaky_worker)
            j2 = client.get(f"/jobs/{job_id}").json()
            print("3. After Attempt 2 retry:", j2["status"], "| result:", j2["result"])
            assert j2["status"] == "completed" and j2["attempts"] == 2
            assert j2["result"]["audited_docs"] == 50

        q.close()
        print("\n✅ ALL DURABLE JOB QUEUE + RETRY + POLLING CHECKS PASSED!")


if __name__ == "__main__":
    main()
