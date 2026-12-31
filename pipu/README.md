# Pipu — Production AI Task Maestro

**Pipu** is a production-engineered personal AI Task Maestro built with **LangGraph**, persistent **SQLite (WAL + FTS5)** memory, **Agentic Corrective RAG**, **Human-in-the-Loop (`interrupt`)** approval gates, **FastAPI SSE streaming**, **Model Context Protocol (MCP)**, **Telegram Bot**, **LangSmith Tracing**, and an **Automated Evals Suite**.

---

## 🏗️ Complete Graph Architecture

```text
User Input (CLI / FastAPI SSE / Telegram / MCP / LangGraph Studio)
   │
   ▼
[ pipu ] (Loads SQLite Profile + ToDos + Custom Rules + Enforces Input & Loop Guardrails)
   │
   ├──► Direct Reply ───────────────────────────────────────────────────► [ END ]
   ├──► `memory(profile | todo | instructions)` ──► [ update_* ] ───────┐
   ├──► `remove(task_ids, reason)` ───────────────► [ delete_todos ] ⏸️ ┤ (Human-in-the-Loop)
   ├──► `notes(query)` ───────────────────────────► [ knowledge_rag ] ──┤ (Hybrid RAG + Grader + Web Fallback)
   └──► `search(query)` ──────────────────────────► [ web_search ] ─────┘ (Tavily)
                                                            │
                                                            ▼
                                                  Loops back to [ pipu ]
```

---

## ⚙️ Setup & Installation

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r pipu/requirements.txt

# 3. Configure environment variables
cp pipu/.env.example .env
# Add your GROQ_API_KEY (and optional TAVILY_API_KEY / LANGSMITH_API_KEY) to .env
```

---

## 🚀 Running Pipu

### 1. Interactive Terminal CLI (Persistent SQLite)
```bash
python pipu/cli.py
```
*Inside CLI:* `/tasks`, `/profile`, `/rules`, `/notes`, `/note Title :: Text`, `/stream`, `/new`, `/quit`.

### 2. FastAPI Backend + Browser Streaming UI
```bash
uvicorn pipu.api:app --reload --port 8000
```
- **Browser Chat UI:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### 3. Model Context Protocol (MCP) Server
```bash
# stdio transport (Claude Desktop / Cursor / MCP clients)
python pipu/mcp_server.py

# Streamable HTTP transport
python pipu/mcp_server.py --http
```

### 4. LangGraph / LangSmith Studio Server
```bash
langgraph dev --config pipu/langgraph.json --port 2024
```
*Open:* `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

### 5. Automated Evaluation Suite
```bash
# Deterministic offline evals (< 1s, 0 API tokens)
python pipu/evals.py --mode offline

# Full 12-case eval suite (Trajectory, Memory, HITL, RAG & LLM-as-a-Judge)
python pipu/evals.py --mode full
```

---

## 📁 Project Files

| File | Purpose |
| :--- | :--- |
| `config.py` | Loads `.env`, configures LangSmith Agent Addressing, and provides `get_llm()`. |
| `schemas.py` | Pydantic models for `Profile`, `ToDoItem`, `ToDoBatch`, and tools (`memory`, `remove`, `notes`, `search`). |
| `prompts.py` | System prompt and structured extraction prompts. |
| `store.py` | Thread-safe WAL `SqliteStore(BaseStore)` + `SqliteSaver` + Studio two-way sync. |
| `tools.py` | Input size cap (`4,000` chars), loop hop cap (`4` hops/turn), HITL parser, and safe Tavily search. |
| `rag.py` | Corrective RAG: SQLite FTS5 BM25 + NumPy TF-IDF RRF retriever, chunk grader, and web fallback. |
| `agent.py` | Main `StateGraph` assembly exporting `graph` (Studio), `compile_local()`, and `compile_persistent()`. |
| `api.py` | FastAPI REST + Server-Sent Events (SSE) streaming backend and HITL resume endpoints. |
| `ui.html` | Built-in streaming web chat interface served at `/`. |
| `mcp_server.py` | Exposes Pipu tools and knowledge base via Model Context Protocol (stdio & HTTP). |
| `telegram_bot.py` | Multi-channel Telegram assistant with inline HITL approval buttons. |
| `cli.py` | Interactive terminal chat + `--once` single-shot runner with HITL approval prompts. |
| `evals.py` | 12-case automated evaluation runner outputting console scorecard + `eval_report.json`. |
