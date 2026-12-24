"""
Verify RBAC-Scoped TTL Cache & Sliding-Window Rate Limiter.

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/enterprise_ops/test_cache_ratelimit.py
"""

import time
from fastapi.testclient import TestClient
from cache_and_ratelimit import create_shielded_app


def main() -> None:
    app = create_shielded_app(max_requests=3, ttl_seconds=30.0)

    with TestClient(app) as client:
        q = "What is the VP of Sales salary?"

        # 1. HR Cache Miss (~80ms)
        t0 = time.perf_counter()
        r1 = client.post("/ask", json={"user_id": "hr_1", "user_role": "hr", "question": q})
        t_miss = round((time.perf_counter() - t0) * 1000, 2)
        assert r1.status_code == 200 and r1.json()["cache_hit"] is False
        print(f"1. HR Miss: {t_miss} ms | {r1.json()['answer']}")

        # 2. HR Cache Hit (<5ms)
        t0 = time.perf_counter()
        r2 = client.post("/ask", json={"user_id": "hr_1", "user_role": "hr", "question": q})
        t_hit = round((time.perf_counter() - t0) * 1000, 2)
        assert r2.status_code == 200 and r2.json()["cache_hit"] is True
        print(f"2. HR Hit:  {t_hit} ms (cached!)")

        # 3. Sales user asking the EXACT same question MUST NOT get HR's cached answer!
        r_sales = client.post("/ask", json={"user_id": "sales_1", "user_role": "sales", "question": q})
        assert r_sales.status_code == 200 and r_sales.json()["cache_hit"] is False
        assert "68,00,000" not in r_sales.json()["answer"]
        print(f"3. Sales Isolation OK: {r_sales.json()['answer']}")

        # 4. Rate Limit Test for hr_1 (used 2 of 3 requests; 3rd succeeds, 4th returns 429)
        r3 = client.post("/ask", json={"user_id": "hr_1", "user_role": "hr", "question": q})
        assert r3.status_code == 200
        r4 = client.post("/ask", json={"user_id": "hr_1", "user_role": "hr", "question": q})
        assert r4.status_code == 429 and "Retry-After" in r4.headers
        print(f"4. Rate Limit Enforced (4th req): HTTP {r4.status_code} | {r4.json()['detail']}")

    print("\n✅ ALL CACHE + RBAC ISOLATION + RATE LIMIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
