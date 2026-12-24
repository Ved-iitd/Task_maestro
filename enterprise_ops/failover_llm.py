"""
Provider Failover Demo (`enterprise_ops/failover_llm.py`):
Demonstrates LangChain's `.with_fallbacks([...])` so a 503/429 outage on the primary
model provider automatically fails over to a backup model without crashing.
"""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


def build_resilient_chain():
    """Primary model fails with 503; LangChain automatically routes to backup."""
    def failing_primary(_messages):
        raise RuntimeError("503 Service Unavailable: Primary provider (Groq) is down!")

    primary = RunnableLambda(failing_primary)
    backup = GenericFakeChatModel(
        messages=iter([AIMessage(content="Backup model responded cleanly (zero downtime)!")])
    )
    return primary.with_fallbacks([backup])


def main() -> None:
    chain = build_resilient_chain()
    reply = chain.invoke("Hello, are you online?")
    print("Failover Reply:", reply.content)
    assert "Backup model responded cleanly" in reply.content
    print("✅ Provider Failover verified!")


if __name__ == "__main__":
    main()
