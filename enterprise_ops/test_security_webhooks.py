"""
Verify JWT Auth, PII Redaction, and Event-Driven Webhooks.

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/enterprise_ops/test_security_webhooks.py
"""

from fastapi.testclient import TestClient
from security_webhooks import PROCESSED_EVENTS, WEBHOOK_SECRET, app, create_access_token, redact_pii


def main() -> None:
    # 1. PII Redaction check
    raw = "Contact me at vedant@example.com or +91-9876543210, PAN ABCDE1234F."
    masked = redact_pii(raw)
    print("1. PII Masked:", masked)
    assert "vedant@example.com" not in masked
    assert "9876543210" not in masked
    assert "ABCDE1234F" not in masked

    with TestClient(app) as client:
        # 2. Unauthenticated request MUST be rejected (401)
        r_no_auth = client.post("/secure/query", json={"question": "Show salaries"})
        assert r_no_auth.status_code == 401
        print("2. Unauthenticated request blocked with 401 OK")

        # 3. Valid JWT enforces role from token
        token = create_access_token(user_id="vedant", role="sales")
        r_ok = client.post(
            "/secure/query",
            headers={"Authorization": f"Bearer {token}"},
            json={"question": "Email invoice to client@acme.com"},
        )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["enforced_role"] == "sales"
        assert "[REDACTED_EMAIL]" in data["sanitized_question"]
        print("3. JWT-authenticated + PII-redacted query OK:", data)

        # 4. Webhook secret check + BackgroundTasks execution
        r_bad_wh = client.post(
            "/webhooks/ticket",
            headers={"X-Webhook-Secret": "wrong"},
            json={"ticket_id": "T-1", "customer_email": "a@b.com", "message": "Help"},
        )
        assert r_bad_wh.status_code == 401

        r_wh = client.post(
            "/webhooks/ticket",
            headers={"X-Webhook-Secret": WEBHOOK_SECRET},
            json={
                "ticket_id": "T-101",
                "customer_email": "a@b.com",
                "message": "Refund order for a@b.com",
            },
        )
        assert r_wh.status_code == 202
        assert len(PROCESSED_EVENTS) == 1
        assert "[REDACTED_EMAIL]" in PROCESSED_EVENTS[0]["sanitized_prompt"]
        print("4. Webhook 202 Accepted + BackgroundTask PII-safe processing OK!")

    print("\n✅ ALL JWT AUTH, PII REDACTION & WEBHOOK CHECKS PASSED!")


if __name__ == "__main__":
    main()
