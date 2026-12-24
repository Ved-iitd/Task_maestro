# Enterprise Agentic AI Backend & Security Shields

Production-grade backend components for secure, low-latency enterprise AI systems.

## Modules

### 1. RBAC & Table-Safe RAG (`enterprise_rag/`)
- `engine.py` — Database-level Role-Based Access Control (RBAC) isolating confidential HR documents (`docs/hr_salaries_2026.md`) from Sales/general roles (`docs/shipping_rates_2026.md`).
- `test_enterprise_rag.py` — Automated verification of role-scoped retrieval isolation.

### 2. Production Ops, Security & Cost Shields (`enterprise_ops/`)
- `cache_and_ratelimit.py` — **Role-Scoped TTL Cache** (`sha256(user_role::normalized_query)` preventing cross-role cache leaks, ~1.5 ms cache hits) + **Sliding-Window Rate Limiter** (HTTP `429` with `Retry-After`).
- `security_webhooks.py` — HS256 JWT authentication, PII redaction, and secure webhook handling.
- `parallel_auditor.py` — Parallel Map-Reduce (`Send()`) contract auditor with fast/strong model routing (~3x speedup: `0.758s -> 0.259s`).
- `failover_llm.py` — Automatic backup LLM failover wrapper.
- `load_test.py` — 20-user concurrency load benchmark (`5.83 ms` p95 latency).
- `docker-compose.yml` — Containerized deployment config.

### 3. CI/CD Eval Gate (`.github/workflows/`)
- `enterprise_eval_gate.yml` — Automated GitHub Actions evaluation & regression gate.

## Quick Verification

```bash
python enterprise_ops/test_cache_ratelimit.py
python enterprise_ops/test_security_webhooks.py
python enterprise_ops/test_parallel.py
python enterprise_rag/test_enterprise_rag.py
```
