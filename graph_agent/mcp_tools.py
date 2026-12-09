"""Load the agent's READ tools from our MCP server (Step 6b).

Until now the graph imported its tools as Python functions. Here it gets
them the way any MCP client does: it starts mcp_server/server.py as a
subprocess, asks "tools/list", and wraps each MCP tool as a LangChain tool.

    LangGraph agent (MCP client)  ──stdio / JSON-RPC──►  mcp_server/server.py

MCP tools are ASYNC (each call is a message to another process and a wait
for its answer), which is why the graph now runs with `await app.astream(...)`.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Only these MCP tools are given to the agent. The server's save_draft /
# save_reply_draft are left out on purpose: this agent writes emails with its
# own draft_email / draft_reply tools, which ask YOU and can send.
READ_TOOLS = {"list_emails", "summarize_email", "summarize_latest_emails"}


@asynccontextmanager
async def mcp_read_tools():
    """Start the MCP server, yield its read tools, stop the server afterwards.

    Use it as:
        async with mcp_read_tools() as tools:
            ...   # the server process runs while we're inside this block

    `yield` inside an @asynccontextmanager means: give this to the `as`
    variable, wait until the `async with` block ends, then clean up.
    """
    # How to start the server: the same command the MCP Inspector used.
    client = MultiServerMCPClient({
        "email": {
            "command": sys.executable,       # this venv's python
            "args": [str(PROJECT_ROOT / "mcp_server" / "server.py")],
            "transport": "stdio",
        }
    })
    # ONE session = one server process for the whole chat. Without it, every
    # tool call would start a new server process and log in to Gmail again.
    async with client.session("email") as session:
        tools = await load_mcp_tools(session)            # sends tools/list
        yield [t for t in tools if t.name in READ_TOOLS]
