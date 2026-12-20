"""
Unified AI Engineering Control Center (`portal/app.py`):
Serves a single interactive website (`http://127.0.0.1:8050`) to run and test:
  1. Enterprise RBAC + Table-Safe RAG (`enterprise_rag/`)
  2. Parallel Multi-Agent Contract Auditor (`enterprise_ops/parallel_auditor.py`)
  3. JWT Auth + PII Redaction (`enterprise_ops/security_webhooks.py`)
  4. Document AI Invoice Math Validator (`doc_ai/`)
  5. Playwright Browser Agent + HITL (`browser_agent/`)
  6. Durable Job Queue + Auto-Retry (`job_queue/`)
  7. Low-Latency Voice AI Pipeline (`voice_agent/`)

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/uvicorn portal.app:app --reload --port 8050
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from langgraph.types import Command
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from browser_agent.agent import build_browser_graph  # noqa: E402
from doc_ai.invoice_extractor import Invoice, LineItem  # noqa: E402
from enterprise_ops.parallel_auditor import build_auditor_graph  # noqa: E402
from enterprise_ops.security_webhooks import create_access_token, redact_pii  # noqa: E402
from enterprise_rag.engine import EnterpriseRAGEngine  # noqa: E402
from job_queue.worker_queue import DurableJobQueue  # noqa: E402
from voice_agent.pipeline import run_voice_turn  # noqa: E402

HTML_PATH = Path(__file__).resolve().parent / "index.html"
PORTAL_HTML = (ROOT_DIR / "browser_agent" / "portal.html").as_uri()

rag_engine = EnterpriseRAGEngine(ROOT_DIR / "enterprise_rag" / "docs")
job_queue = DurableJobQueue(ROOT_DIR / "job_queue" / "portal_jobs.db")

app = FastAPI(title="Vedant's AI Engineering Control Center", version="1.0.0")


class RagQueryReq(BaseModel):
    query: str = "What is the Metro Rate and Delivery SLA for 50 kg?"
    user_role: str = "sales"


class AuditorReq(BaseModel):
    contract_text: str = (
        "CloudHost Corp supplies GPU servers at ₹1,20,000/month. "
        "Late payments incur 5% monthly interest. Vendor may process customer PII in US-East."
    )


class SecurityReq(BaseModel):
    user_id: str = "vedant"
    role: str = "sales"
    text: str = "Email invoice to vedant@example.com or call +91-9876543210 (PAN ABCDE1234F)."


class InvoiceValidateReq(BaseModel):
    qty: float = 3
    unit_price: float = 100
    line_total: float = 300


class BrowserRunReq(BaseModel):
    vendor: str = "CloudHost India"
    amount: str = "41300"
    decision: str = "yes"


class JobReq(BaseModel):
    batch_name: str = "Q4_Invoices"
    doc_count: int = 50


class VoiceReq(BaseModel):
    spoken_text: str = "What is my top task today?"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"status": "ok", "modules": 7}


@app.post("/api/rag/query")
def api_rag(req: RagQueryReq):
    hits = rag_engine.retrieve(req.query, user_role=req.user_role, top_k=3)
    return {
        "user_role": req.user_role,
        "count": len(hits),
        "chunks": [
            {
                "source": h.source,
                "stage1_score": h.stage1_score,
                "rerank_score": h.rerank_score,
                "content": h.content,
            }
            for h in hits
        ],
    }


@app.post("/api/auditor/run")
def api_auditor(req: AuditorReq):
    os.environ["AUDIT_OFFLINE_MOCK"] = "1"
    graph = build_auditor_graph()
    res = graph.invoke({"contract_text": req.contract_text, "findings": []})
    return {
        "tracks_completed": len(res["findings"]),
        "findings": res["findings"],
        "final_report": res["final_report"],
    }


@app.post("/api/security/test")
def api_security(req: SecurityReq):
    token = create_access_token(req.user_id, req.role)
    masked = redact_pii(req.text)
    return {
        "jwt_preview": token[:36] + "...",
        "enforced_role": req.role,
        "redacted_text": masked,
    }


@app.post("/api/doc-ai/validate")
def api_doc_ai(req: InvoiceValidateReq):
    try:
        item = LineItem(
            description="API Credits",
            qty=req.qty,
            unit_price=req.unit_price,
            line_total=req.line_total,
        )
        inv = Invoice(
            vendor_name="CloudHost India",
            invoice_number="INV-2026-01",
            line_items=[item],
            tax_amount=0.0,
            grand_total=item.line_total,
        )
        return {"valid": True, "invoice": inv.model_dump()}
    except ValidationError as exc:
        return {"valid": False, "error": exc.errors()[0]["msg"]}


def _run_playwright_sync(vendor: str, amount: str, decision: str) -> dict:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        graph = build_browser_graph(page)
        cfg = {"configurable": {"thread_id": f"web-{vendor}-{amount}"}}
        out = graph.invoke(
            {"url": PORTAL_HTML, "vendor": vendor, "amount": amount, "page_summary": "", "final_status": ""},
            config=cfg,
        )
        snap = graph.get_state(cfg)
        paused = bool(snap.interrupts)
        resumed = graph.invoke(Command(resume=decision), config=cfg)
        browser.close()
        return {
            "scraped": out["page_summary"],
            "paused_at_hitl": paused,
            "decision": decision,
            "final_status": resumed["final_status"],
        }


@app.post("/api/browser/run")
async def api_browser(req: BrowserRunReq):
    return await run_in_threadpool(_run_playwright_sync, req.vendor, req.amount, req.decision)


@app.post("/api/jobs/demo")
def api_jobs_demo(req: JobReq):
    job_id = job_queue.enqueue("batch_pdf_audit", req.model_dump(), max_retries=2)

    def flaky(task_type: str, payload: dict, attempt: int) -> dict:
        if attempt == 1:
            raise ConnectionError("Simulated transient timeout on Attempt 1")
        return {"audited_docs": payload["doc_count"], "batch": payload["batch_name"], "ok": True}

    job_queue.process_next(flaky)
    after_1 = job_queue.get_job(job_id)
    job_queue.process_next(flaky)
    after_2 = job_queue.get_job(job_id)
    return {"job_id": job_id, "after_attempt_1": after_1, "after_attempt_2": after_2}


@app.post("/api/voice/run")
async def api_voice(req: VoiceReq):
    metrics = await run_voice_turn(req.spoken_text.encode("utf-8"))
    return {
        "transcript": metrics.transcript,
        "sentences_spoken": metrics.sentences_spoken,
        "time_to_first_audio_sec": metrics.time_to_first_audio_sec,
        "total_time_sec": metrics.total_time_sec,
    }
