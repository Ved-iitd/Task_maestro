# Pipu Architecture & Engineering Notes

## Memory Architecture
- **Short-Term Memory (`SqliteSaver`)**: Stores conversation checkpoints per `thread_id` in `pipu_memory.db` using SQLite WAL mode.
- **Long-Term Memory (`SqliteStore`)**: Implements LangGraph's `BaseStore` interface (`batch` / `abatch`) storing `profile`, `todos`, and `instructions` namespaced by `user_id`.
- **Studio Sync**: `sync_studio_and_sqlite` keeps LangGraph Studio's runtime store synchronized with `pipu_memory.db` and exposes `memory_snapshot` in `PipuState`.

## Production Guardrails
- **Input Guardrail**: User messages exceeding `4,000` characters are truncated safely before reaching Groq.
- **Loop Budget**: Tool hops are capped at `MAX_TOOL_HOPS_PER_TURN = 4` per user message so Pipu never enters an infinite loop.
- **Human-in-the-Loop (`interrupt`)**: Permanent task deletion via `remove` pauses inside `delete_todos` and requires explicit human `yes`/`no` approval.
