"""
Pipu Mobile Telegram Bot (`pipu/telegram_bot.py`).

Uses Telegram Bot HTTP Long-Polling via `httpx` (zero extra packages needed!) and connects
your phone directly to Pipu's persistent SQLite database + Human-in-the-Loop approval buttons!

Setup (30 seconds):
  1. Open Telegram -> search `@BotFather` -> send `/newbot` -> copy the token (`123456:ABC-...`).
  2. Add `TELEGRAM_BOT_TOKEN=123456:ABC-...` to your `.env` file (optional: `TELEGRAM_DEFAULT_USER=vedant`).
  3. Run:
     /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/telegram_bot.py
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

try:
    from .config import configure_tracing
except ImportError:
    from config import configure_tracing

configure_tracing()

import httpx  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.types import Command  # noqa: E402

try:
    from .agent import compile_persistent
    from .store import DEFAULT_DB_PATH
except ImportError:
    from agent import compile_persistent
    from store import DEFAULT_DB_PATH


class PipuTelegramBot:
    """Long-polling Telegram bridge with inline HITL [Approve / Cancel] buttons."""

    def __init__(self, token: str, db_path: str = str(DEFAULT_DB_PATH)) -> None:
        self.api_base = f"https://api.telegram.org/bot{token}"
        self.pipu, self.checkpointer, self.store = compile_persistent(db_path)
        self.default_owner = os.environ.get("TELEGRAM_DEFAULT_USER", "vedant")
        # Map Telegram chat_id -> active LangGraph thread_id
        self.active_threads: dict[int, str] = {}

    def close(self) -> None:
        wait_for_all_tracers()
        self.store.close()
        self.checkpointer.conn.close()

    def _thread_for_chat(self, chat_id: int) -> str:
        if chat_id not in self.active_threads:
            self.active_threads[chat_id] = f"tg-{chat_id}"
        return self.active_threads[chat_id]

    def _user_for_chat(self, chat_id: int) -> str:
        # Use configured owner ID if single-user personal bot, else isolate per chat_id
        if os.environ.get("TELEGRAM_MULTI_USER", "false").lower() == "true":
            return f"tg_{chat_id}"
        return self.default_owner

    def _send(
        self,
        client: httpx.Client,
        chat_id: int,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text[:4000]}
        if reply_markup:
            payload["reply_markup"] = reply_markup
        client.post(f"{self.api_base}/sendMessage", json=payload, timeout=15.0)

    def _handle_graph_turn(self, client: httpx.Client, chat_id: int, graph_input: Any) -> None:
        thread_id = self._thread_for_chat(chat_id)
        user_id = self._user_for_chat(chat_id)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
                "category": "general",
            },
            "recursion_limit": 12,
        }

        result = self.pipu.invoke(graph_input, config=config)
        snap = self.pipu.get_state(config)
        interrupts = getattr(snap, "interrupts", None) or ()

        if interrupts:
            info = interrupts[0].value
            tasks = info.get("tasks", []) if isinstance(info, dict) else []
            task_lines = "\n".join(f"• [{t['id']}] {t['task']}" for t in tasks)
            keyboard = {
                "inline_keyboard": [
                    [
                        {"text": "✅ Approve Delete", "callback_data": "hitl:yes"},
                        {"text": "❌ Keep Task", "callback_data": "hitl:no"},
                    ]
                ]
            }
            self._send(
                client,
                chat_id,
                f"⚠️ Human Approval Required\nPermanently delete:\n{task_lines}",
                reply_markup=keyboard,
            )
            return

        msgs = result.get("messages", [])
        reply = msgs[-1].content if msgs else "(No response)"
        self._send(client, chat_id, reply)

    def process_update(self, client: httpx.Client, update: dict[str, Any]) -> None:
        # 1. Handle inline button taps ([Approve Delete] / [Keep Task])
        if "callback_query" in update:
            cb = update["callback_query"]
            cb_id = cb["id"]
            chat_id = cb["message"]["chat"]["id"]
            data: str = cb.get("data", "")
            client.post(f"{self.api_base}/answerCallbackQuery", json={"callback_query_id": cb_id})

            if data.startswith("hitl:"):
                decision = data.split(":", 1)[1]
                self._handle_graph_turn(client, chat_id, Command(resume=decision))
            return

        # 2. Handle text messages & slash commands
        msg = update.get("message")
        if not msg or "text" not in msg:
            return

        chat_id: int = msg["chat"]["id"]
        text: str = msg["text"].strip()

        if text == "/start":
            self._send(
                client,
                chat_id,
                "🤖 Pipu Telegram Bot is live!\n"
                "• Send any message to manage tasks, search your RAG notes, or search the web.\n"
                "• /tasks — view saved SQLite tasks\n"
                "• /new — start a fresh chat thread",
            )
            return

        if text == "/new":
            self.active_threads[chat_id] = f"tg-{chat_id}-{uuid.uuid4().hex[:5]}"
            self._send(client, chat_id, f"✨ Started fresh thread ({self.active_threads[chat_id]}). SQLite memory intact!")
            return

        if text == "/tasks":
            user_id = self._user_for_chat(chat_id)
            items = self.store.search(("todos", "general", user_id))
            if not items:
                self._send(client, chat_id, "📋 Your To-Do list is currently empty.")
                return
            lines = [
                f"• [{i.key}] {i.value.get('task')} ({i.value.get('priority')}, {i.value.get('status')})"
                for i in items
            ]
            self._send(client, chat_id, "📋 Saved SQLite Tasks:\n" + "\n".join(lines))
            return

        self._handle_graph_turn(client, chat_id, {"messages": [HumanMessage(content=text)]})

    def run_polling(self) -> None:
        offset = 0
        print("📱 Pipu Telegram Bot started (Long-Polling mode). Press Ctrl+C to stop.")
        with httpx.Client(timeout=40.0) as client:
            while True:
                try:
                    resp = client.get(
                        f"{self.api_base}/getUpdates",
                        params={"offset": offset, "timeout": 25},
                    )
                    resp.raise_for_status()
                    for upd in resp.json().get("result", []):
                        offset = upd["update_id"] + 1
                        self.process_update(client, upd)
                except KeyboardInterrupt:
                    print("\nStopping Telegram bot...")
                    break
                except Exception as exc:
                    print(f"Polling error ({type(exc).__name__}: {exc}), retrying in 3s...")
                    time.sleep(3)


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("⚠️  Set TELEGRAM_BOT_TOKEN in .env first (get one free in 20s from @BotFather on Telegram)!")
        raise SystemExit(1)

    bot = PipuTelegramBot(token=token)
    try:
        bot.run_polling()
    finally:
        bot.close()


if __name__ == "__main__":
    main()
