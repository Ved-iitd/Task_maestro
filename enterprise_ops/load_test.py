"""
20-Concurrent-User Async Load Test (`enterprise_ops/load_test.py`):
Fires 20 simultaneous JWT-authenticated requests at FastAPI and measures success rate & p95 latency.

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/enterprise_ops/load_test.py
"""

from __future__ import annotations

import asyncio
import time

import httpx
from security_webhooks import app, create_access_token


async def send_one(client: httpx.AsyncClient, idx: int, token: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    resp = await client.post(
        "/secure/query",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": f"User {idx} asks: check order for user{idx}@acme.com"},
    )
    return resp.status_code, time.perf_counter() - t0


async def main() -> None:
    token = create_access_token(user_id="load_tester", role="sales")
    transport = httpx.ASGITransport(app=app)

    t_start = time.perf_counter()
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        results = await asyncio.gather(*(send_one(client, i, token) for i in range(20)))
    total_wall = round(time.perf_counter() - t_start, 4)

    statuses = [s for s, _ in results]
    latencies = sorted(lat for _, lat in results)
    p95 = round(latencies[int(len(latencies) * 0.95) - 1] * 1000, 2)
    success = sum(1 for s in statuses if s == 200)

    print(f"Concurrent Requests: 20 | Success (200 OK): {success}/20")
    print(f"Total Wall Time: {total_wall}s | p95 Latency: {p95} ms")
    assert success == 20, f"Expected 20/20 200 OK, got {statuses}"
    print("✅ 20-User Concurrency Load Test passed!")


if __name__ == "__main__":
    asyncio.run(main())
