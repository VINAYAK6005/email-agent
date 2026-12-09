"""The email tools as an MCP server (Step 6).

Any MCP client (Claude Code, Claude Desktop, MCP Inspector, our LangGraph
agent) starts this file as a subprocess and talks to it over stdin/stdout
(the "stdio" transport), using JSON-RPC messages:

    client → server:  initialize
    client → server:  tools/list            "what tools do you have?"
    server → client:  [list_emails, ...]    (names, descriptions, JSON schemas)
    client → server:  tools/call list_emails {"limit": 3}
    server → client:  "[{...}, {...}]"

Safety design: this server has NO tool that sends email. We don't control
which client connects or whether it asks the user before calling a tool,
so the server only offers safe capabilities: reading, summarizing, and
saving drafts to Gmail. A human sends the draft from Gmail.

IMPORTANT for stdio servers: never print() to stdout here. stdout is the
JSON-RPC channel; a stray print would corrupt the protocol.

Run it for testing:   python -m mcp_server.server   (waits silently for a client)
"""

import sys
from pathlib import Path

# Make the project's modules (config, mail, agent) importable no matter which
# folder the client starts this file from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from agent import tools as classic  # noqa: E402
from mail.gmail_drafts import save_draft as _save_draft  # noqa: E402
from mail.reader import fetch_email_by_uid  # noqa: E402

mcp = FastMCP("email-agent")


# Like LangChain's @tool, @mcp.tool() builds the tool's JSON schema from the
# function name, type hints, defaults and docstring.

@mcp.tool()
def list_emails(limit: int = 5, unread_only: bool = False) -> str:
    """List the newest emails in the inbox: uid, sender, subject, date, read status.

    Returns metadata only, NOT the email content: call summarize_email with a
    uid to know what an email says. limit: 1-20. unread_only: only unread emails.
    """
    return classic.list_emails(limit=limit, unread_only=unread_only)


@mcp.tool()
def summarize_email(uid: str) -> str:
    """Summarize the content of one email, found by its uid.

    Use it when the user asks what a specific email says. You need a uid
    from list_emails.
    """
    return classic.summarize_email(uid)


@mcp.tool()
def summarize_latest_emails(limit: int = 5, unread_only: bool = False) -> str:
    """Fetch the newest emails AND summarize each one, in a single step.

    Use it when the user asks to summarize their latest, recent or unread emails.

    Args:
        limit: How many emails to summarize (1-10).
        unread_only: True to summarize only unread emails.
    """
    return classic.summarize_latest_emails(limit=limit, unread_only=unread_only)


@mcp.tool()
def save_draft(to: str, subject: str, body: str) -> str:
    """Save a NEW email to Gmail Drafts. Does NOT send it.

    The user reviews and sends the draft from Gmail.
    """
    try:
        _save_draft(to, subject, body)
    except ValueError as exc:          # invalid address
        return f"Not saved: {exc}"
    return (f"Draft saved in Gmail Drafts (to {to}, subject '{subject}'). "
            "It was NOT sent: the user can review and send it from Gmail.")

@mcp.tool()
def save_reply_draft(uid: str, body: str) -> str:
    """Save a REPLY to an existing email (found by uid) in Gmail Drafts. Does NOT send it.

    The recipient, subject and threading come from the original email. The
    user reviews and sends the draft from Gmail.
    """
    original = fetch_email_by_uid(str(uid))
    if original is None:
        return f"No email with uid {uid}."
    subject = original.subject
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"
    _save_draft(original.sender, subject, body, in_reply_to=original.message_id)
    return (f"Reply draft saved in Gmail Drafts (to {original.sender}, subject "
            f"'{subject}'). It was NOT sent: the user can review and send it from Gmail.")


if __name__ == "__main__":
    mcp.run()  # default transport: stdio
