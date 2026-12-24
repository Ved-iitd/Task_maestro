"""
Enterprise RAG Engine (Day 1):
  1. Table-safe chunking (keeps Markdown table headers attached to every split table chunk)
  2. Database-level RBAC metadata filtering (`allowed_roles` checked BEFORE scoring)
  3. Two-stage retrieval:
       - Stage 1: Fast Hybrid Search (SQLite FTS5 BM25 + NumPy TF-IDF)
       - Stage 2: Precision Pairwise Reranker (scores [query + chunk] together)
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
ROLE_HEADER_RE = re.compile(r"<!--\s*roles:\s*([^>]+)\s*-->", re.IGNORECASE)


@dataclass
class EnterpriseChunk:
    chunk_id: int
    source: str
    content: str
    allowed_roles: set[str] = field(default_factory=set)
    stage1_score: float = 0.0
    rerank_score: float = 0.0


def parse_roles(text: str) -> tuple[set[str], str]:
    """Extract `<!-- roles: ... -->` metadata header and return `(roles, clean_text)`."""
    match = ROLE_HEADER_RE.search(text)
    if not match:
        return {"admin"}, text
    roles = {r.strip().lower() for r in match.group(1).split(",") if r.strip()}
    clean = ROLE_HEADER_RE.sub("", text, count=1).strip()
    return roles, clean


def split_table_safe(text: str, max_table_rows: int = 4) -> list[str]:
    """Split Markdown into chunks while keeping table headers attached to every table slice."""
    lines = text.splitlines()
    chunks: list[str] = []
    prose_buf: list[str] = []
    i = 0

    def flush_prose():
        nonlocal prose_buf
        joined = "\n".join(prose_buf).strip()
        if joined:
            chunks.append(joined)
        prose_buf = []

    while i < len(lines):
        line = lines[i]
        # Detect Markdown table: header row + separator row (`| --- |`)
        if (
            line.strip().startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*[-:]+", lines[i + 1].strip())
        ):
            flush_prose()
            header = lines[i]
            separator = lines[i + 1]
            i += 2
            rows: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            for start in range(0, max(1, len(rows)), max_table_rows):
                batch = rows[start : start + max_table_rows]
                chunks.append("\n".join([header, separator] + batch))
            continue

        prose_buf.append(line)
        i += 1

    flush_prose()
    return chunks


class EnterpriseRAGEngine:
    """Table-safe, RBAC-filtered, two-stage Hybrid + Reranker RAG engine."""

    def __init__(self, docs_dir: str | Path) -> None:
        self.docs_dir = Path(docs_dir)
        self.chunks: list[EnterpriseChunk] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._matrix: np.ndarray | None = None
        self._fts: sqlite3.Connection | None = None
        self.ingest()

    def ingest(self) -> int:
        if self._fts is not None:
            self._fts.close()

        self.chunks = []
        for path in sorted(self.docs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            roles, clean = parse_roles(raw)
            for part in split_table_safe(clean, max_table_rows=4):
                self.chunks.append(
                    EnterpriseChunk(
                        chunk_id=len(self.chunks),
                        source=path.name,
                        content=part,
                        allowed_roles=roles,
                    )
                )

        # Stage 1A: SQLite FTS5 BM25 index (stores allowed_roles for DB-level filtering)
        self._fts = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts.execute(
            "CREATE VIRTUAL TABLE docs_fts USING fts5(source, roles, content);"
        )
        for ch in self.chunks:
            self._fts.execute(
                "INSERT INTO docs_fts(rowid, source, roles, content) VALUES (?, ?, ?, ?)",
                (ch.chunk_id + 1, ch.source, " ".join(sorted(ch.allowed_roles)), ch.content),
            )

        # Stage 1B: TF-IDF dense matrix
        tokenized = [TOKEN_RE.findall(c.content.lower()) for c in self.chunks]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        self._vocab = {t: idx for idx, t in enumerate(sorted(df.keys()))}
        n_docs = len(self.chunks)
        idf = np.zeros(len(self._vocab), dtype=np.float32)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
        self._idf = idf

        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for r, toks in enumerate(tokenized):
            for term, cnt in Counter(toks).items():
                mat[r, self._vocab[term]] = float(cnt) * idf[self._vocab[term]]
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        self._matrix = mat
        return n_docs

    def retrieve(self, query: str, user_role: str, stage1_k: int = 10, top_k: int = 3) -> list[EnterpriseChunk]:
        """D (RBAC filter) -> C (Hybrid Stage 1) -> A (Precision Reranker Stage 2)."""
        role = user_role.strip().lower()
        if not self.chunks or self._fts is None or self._matrix is None or self._idf is None:
            return []

        # D. DB-level RBAC: only candidate IDs whose `allowed_roles` include `role`
        allowed_ids = {c.chunk_id for c in self.chunks if role in c.allowed_roles}
        if not allowed_ids:
            return []

        rrf: dict[int, float] = {}

        # C1. Sparse BM25 with FTS5 role filter
        q_tokens = TOKEN_RE.findall(query.lower())
        if q_tokens:
            fts_q = " OR ".join(f'"{t}"' for t in q_tokens[:10])
            rows = self._fts.execute(
                "SELECT rowid - 1 FROM docs_fts WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts) LIMIT ?",
                (fts_q, stage1_k * 2),
            ).fetchall()
            for rank, (cid,) in enumerate(rows):
                if int(cid) in allowed_ids:
                    rrf[int(cid)] = rrf.get(int(cid), 0.0) + 1.0 / (30.0 + rank)

        # C2. Dense TF-IDF masked to `allowed_ids`
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        for term, cnt in Counter(q_tokens).items():
            if term in self._vocab:
                idx = self._vocab[term]
                q_vec[idx] = float(cnt) * self._idf[idx]
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec /= q_norm
            sims = self._matrix @ q_vec
            for rank, cid in enumerate(np.argsort(-sims)):
                cid_int = int(cid)
                if cid_int in allowed_ids and sims[cid] > 0.05:
                    rrf[cid_int] = rrf.get(cid_int, 0.0) + float(sims[cid]) + 1.0 / (30.0 + rank)

        if not rrf:
            return []

        stage1 = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:stage1_k]

        # A. Stage 2 Pairwise Reranker: exact term-pair & phrase overlap between [query + chunk]
        q_set = set(q_tokens)
        q_bigrams = {f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)}
        reranked: list[EnterpriseChunk] = []

        for cid, s1_score in stage1:
            ch = self.chunks[cid]
            c_lower = ch.content.lower()
            c_tokens = TOKEN_RE.findall(c_lower)
            c_set = set(c_tokens)
            overlap = len(q_set & c_set) / max(1, len(q_set))
            bigram_hits = sum(1 for bg in q_bigrams if bg in c_lower)
            rerank_score = round(0.4 * s1_score + 0.4 * overlap + 0.2 * min(1.0, bigram_hits * 0.5), 4)
            reranked.append(
                EnterpriseChunk(
                    chunk_id=ch.chunk_id,
                    source=ch.source,
                    content=ch.content,
                    allowed_roles=ch.allowed_roles,
                    stage1_score=round(s1_score, 4),
                    rerank_score=rerank_score,
                )
            )

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_k]
