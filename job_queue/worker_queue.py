"""
Durable Background Job Queue & Worker (`job_queue/worker_queue.py`):
Demonstrates the exact Redis/Celery production pattern:
  1. FastAPI `POST /jobs/audit` enqueues job to durable storage & returns `202 Accepted` in <5ms
  2. Separate worker pulls queued jobs, retries automatically on failure (`max_retries`), and saves results
  3. Client polls `GET /jobs/{job_id}` for `queued | running | completed | failed`
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

DEFAULT_QUEUE_DB = Path(__file__).resolve().parent / "jobs.db"


class DurableJobQueue:
    """SQLite-backed durable job queue (drop-in pattern for Redis/Celery)."""

    def __init__(self, db_path: str | Path = DEFAULT_QUEUE_DB) -> None:
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 2,
                result TEXT,
                error TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def enqueue(self, task_type: str, payload: dict[str, Any], max_retries: int = 2) -> str:
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT INTO jobs (job_id, task_type, payload, status, attempts, max_retries, updated_at) "
            "VALUES (?, ?, ?, 'queued', 0, ?, ?)",
            (job_id, task_type, json.dumps(payload), max_retries, now),
        )
        self.conn.commit()
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT job_id, task_type, payload, status, attempts, max_retries, result, error, updated_at "
            "FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "job_id": row[0],
            "task_type": row[1],
            "payload": json.loads(row[2]),
            "status": row[3],
            "attempts": row[4],
            "max_retries": row[5],
            "result": json.loads(row[6]) if row[6] else None,
            "error": row[7],
            "updated_at": row[8],
        }

    def process_next(self, handler: Callable[[str, dict[str, Any], int], dict[str, Any]]) -> str | None:
        """Worker step: pull oldest `queued` job, run handler, retry on error up to `max_retries`."""
        row = self.conn.execute(
            "SELECT job_id, task_type, payload, attempts, max_retries FROM jobs "
            "WHERE status = 'queued' ORDER BY updated_at ASC LIMIT 1"
        ).fetchone()
        if not row:
            return None

        job_id, task_type, payload_str, attempts, max_retries = row
        attempts += 1
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "UPDATE jobs SET status = 'running', attempts = ?, updated_at = ? WHERE job_id = ?",
            (attempts, now, job_id),
        )
        self.conn.commit()

        try:
            output = handler(task_type, json.loads(payload_str), attempts)
            self.conn.execute(
                "UPDATE jobs SET status = 'completed', result = ?, error = NULL, updated_at = ? WHERE job_id = ?",
                (json.dumps(output), datetime.now(timezone.utc).isoformat(), job_id),
            )
        except Exception as exc:
            next_status = "queued" if attempts <= max_retries else "failed"
            self.conn.execute(
                "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE job_id = ?",
                (next_status, f"{type(exc).__name__}: {exc}", datetime.now(timezone.utc).isoformat(), job_id),
            )
        self.conn.commit()
        return job_id


class AuditJobRequest(BaseModel):
    batch_name: str = Field(..., min_length=1)
    doc_count: int = Field(default=10, ge=1)


def create_queue_app(queue: DurableJobQueue) -> FastAPI:
    app = FastAPI(title="Durable Job Queue API", version="1.0.0")

    @app.post("/jobs/audit", status_code=status.HTTP_202_ACCEPTED)
    def submit_audit_job(req: AuditJobRequest):
        job_id = queue.enqueue("batch_pdf_audit", req.model_dump())
        return {"job_id": job_id, "status": "queued"}

    @app.get("/jobs/{job_id}")
    def check_job_status(job_id: str):
        job = queue.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    return app
