"""
Pipu MCP Client Demo (`pipu/mcp_client_demo.py`).

Demonstrates a real MCP Client spawning `pipu/mcp_server.py` over a `stdio` subprocess pipe,
performing the JSON-RPC handshake, discovering tools/resources, and calling them!

Usage:
    # 1. Inspect discovered MCP tools, call list_tasks & read resource over stdio:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/mcp_client_demo.py

    # 2. Let an external Qwen LLM dynamically discover & call Pipu's MCP tools:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/mcp_client_demo.py --ask "List my open tasks and check my notes on CRAG"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

try:
    from .config import configure_tracing, get_llm
except ImportError:
    from config import configure_tracing, get_llm

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


async def run_mcp_demo(question: str | None = None) -> None:
    # 1. Define the stdio "USB-C cable" pointing to pipu/mcp_server.py
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    # 2. Spawn subprocess & perform MCP initialize handshake automatically
    async with Client(server_params) as mcp_client:
        tools_list = (await mcp_client.list_tools()).tools
        print("=" * 65)
        print(f"🔌 Connected to `{SERVER_SCRIPT.name}` over stdio!")
        print(f"🛠️  Discovered {len(tools_list)} MCP Tools:")
        for t in tools_list:
            print(f"   • {t.name}: {t.description}")
        print("=" * 65)

        if not question:
            # Direct MCP protocol calls (0 LLM tokens)
            tasks_res = await mcp_client.call_tool("list_tasks", {"user_id": "vedant"})
            print("\n📋 MCP Tool Call -> list_tasks(user_id='vedant'):")
            print(tasks_res.content[0].text)

            prof_res = await mcp_client.read_resource("pipu://profile/vedant")
            print("\n🪪 MCP Resource Read -> pipu://profile/vedant:")
            print(prof_res.contents[0].text)
            return

        # Optional: Let Qwen dynamically bind & invoke discovered MCP tool schemas!
        configure_tracing()
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        from langchain_core.tracers.langchain import wait_for_all_tracers

        openai_tool_schemas = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": getattr(t, "input_schema", None)
                    or getattr(t, "inputSchema", {"type": "object", "properties": {}}),
                },
            }
            for t in tools_list
        ]
        valid_names = ", ".join(t.name for t in tools_list)
        msgs = [
            SystemMessage(content=f"Use ONLY these exact MCP tool names when needed: {valid_names}."),
            HumanMessage(content=question),
        ]

        print(f"\n🧑 Question: {question}")
        try:
            for _ in range(4):
                ai_msg = None
                for attempt in range(3):
                    temp = 0 if attempt == 0 else 0.2
                    bound = get_llm(temperature=temp).bind_tools(openai_tool_schemas)
                    try:
                        ai_msg = bound.invoke(msgs)
                        break
                    except Exception as exc:
                        if attempt == 2 or "tool call validation failed" not in str(exc):
                            raise
                msgs.append(ai_msg)
                if not ai_msg.tool_calls:
                    print(f"\n🤖 External Agent Answer:\n{ai_msg.content}")
                    return

                for tc in ai_msg.tool_calls:
                    print(f"  ↳ Calling MCP server over stdio: {tc['name']}({tc['args']})")
                    mcp_out = await mcp_client.call_tool(tc["name"], tc["args"])
                    text_out = mcp_out.content[0].text if mcp_out.content else ""
                    msgs.append(ToolMessage(content=text_out, tool_call_id=tc["id"]))
        finally:
            wait_for_all_tracers()





def main() -> None:
    parser = argparse.ArgumentParser(description="Test Pipu MCP Server over stdio")
    parser.add_argument("--ask", default=None, help="Optional question for Qwen using discovered MCP tools")
    args = parser.parse_args()
    asyncio.run(run_mcp_demo(args.ask))

if __name__ == "__main__":
    main()

