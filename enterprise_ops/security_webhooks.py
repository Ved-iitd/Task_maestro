"""
Enterprise Security, PII Redaction & Event-Driven Webhooks (`enterprise_ops/security_webhooks.py`):
  1. Cryptographically signed JWT Auth (`Depends(get_current_user)`) — prevents `user_id`/`role` spoofing
  2. PII Redaction (`redact_pii`) — masks emails, phone numbers, and card/PAN patterns before LLM calls
  3. Event-Driven Webhook (`POST /webhooks/ticket`) — verifies webhook secret & processes via BackgroundTasks
"""

from __future__ import annotations

import hmac
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

JWT_SECRET = os.environ.get("ENTERPRISE_JWT_SECRET", "dev-secret-change-in-prod-32bytes!")
JWT_ALGO = "HS256"
WEBHOOK_SECRET = os.environ.get("ENTERPRISE_WEBHOOK_SECRET", "whsec_demo_12345")

# PII Regex Patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")

PROCESSED_EVENTS: list[dict[str, Any]] = []


def redact_pii(text: str) -> str:
    """Mask sensitive PII (emails, phones, cards, PANs) before sending text to external LLMs."""
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = CARD_RE.sub("[REDACTED_CARD]", masked)
    masked = PAN_RE.sub("[REDACTED_PAN]", masked)
    masked = PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def create_access_token(user_id: str, role: str, expires_minutes: int = 60) -> str:
    payload = {
        "sub": user_id,
        "role": role.lower(),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expires_minutes),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
    """FastAPI dependency: extracts and verifies `Bearer <jwt>` identity."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token",
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        decoded = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
        return {"user_id": decoded["sub"], "role": decoded["role"]}
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired JWT: {exc}",
        ) from exc


class QueryInput(BaseModel):
    question: str = Field(..., min_length=1)


class TicketWebhookPayload(BaseModel):
    ticket_id: str
    customer_email: str
    message: str


def process_ticket_background(ticket_id: str, clean_message: str) -> None:
    """Background worker triggered by webhook after returning 202 Accepted."""
    PROCESSED_EVENTS.append(
        {
            "ticket_id": ticket_id,
            "sanitized_prompt": clean_message,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }
    )


app = FastAPI(title="Enterprise Ops Security & Webhook API", version="1.0.0")


@app.post("/auth/token")
def issue_demo_token(user_id: str, role: str = "sales"):
    """Demo endpoint to mint a signed JWT for testing."""
    return {"access_token": create_access_token(user_id, role), "token_type": "bearer"}


@app.post("/secure/query")
def secure_query(body: QueryInput, user: dict[str, str] = Depends(get_current_user)):
    """Identity (`user_id`, `role`) comes ONLY from verified JWT, never from request JSON."""
    clean_q = redact_pii(body.question)
    return {
        "authenticated_user": user["user_id"],
        "enforced_role": user["role"],
        "sanitized_question": clean_q,
    }


@app.post("/webhooks/ticket", status_code=status.HTTP_202_ACCEPTED)
def receive_ticket_webhook(
    payload: TicketWebhookPayload,
    background_tasks: BackgroundTasks,
    x_webhook_secret: str | None = Header(default=None),
):
    """Verify webhook secret, redact PII, and queue background agent processing."""
    if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, WEBHOOK_SECRET):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid webhook secret")

    clean_msg = redact_pii(payload.message)
    background_tasks.add_task(process_ticket_background, payload.ticket_id, clean_msg)
    return {"status": "accepted", "ticket_id": payload.ticket_id}
