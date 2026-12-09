"""Tools for the LangGraph agent, written with LangChain's @tool decorator.

Compare with agent/tools.py (Step 3): there, every tool needed a hand-written
JSON schema. Here, @tool builds the schema for you from:
    - the function name                 -> tool name
    - the type hints (int, bool, str)   -> argument types
    - default values                    -> optional arguments
    - the docstring                     -> tool description
    - the "Args:" section               -> argument descriptions (parse_docstring=True)

The functions just call the Step 3 functions: the email logic is reused,
only the way we DESCRIBE it to the model changes.
"""

from langchain_core.tools import tool
from langgraph.types import interrupt

from agent import tools as classic
from mail.reader import fetch_email_by_uid
from mail.sender import is_valid_email, send_email


@tool(parse_docstring=True)
def list_emails(limit: int = 5, unread_only: bool = False) -> str:
    """List the newest emails (uid, sender, subject, date, read status).

    Returns metadata only, NOT the email content: to know what an email says,
    call summarize_email with its uid.

    Args:
        limit: How many emails to return (1-20).
        unread_only: True to return only unread emails.
    """
    return classic.list_emails(limit=limit, unread_only=unread_only)


@tool(parse_docstring=True)
def summarize_email(uid: str) -> str:
    """Summarize the content of one email, found by its uid.

    Use it when the user asks what a specific email says. You need a uid
    from list_emails.

    Args:
        uid: The uid of the email to summarize.
    """
    return classic.summarize_email(uid)

@tool(parse_docstring=True)
def summarize_latest_emails(limit: int = 5, unread_only: bool = False) -> str:
    """Fetch the newest emails AND summarize each one, in a single step.

    Use it when the user asks to summarize their latest, recent or unread emails.

    Args:
        limit: How many emails to summarize (1-10).
        unread_only: True to summarize only unread emails.
    """
    return classic.summarize_latest_emails(limit=limit, unread_only=unread_only)


# ---------------------------------------------------------------------------
# Part 5b: writing emails, with human approval INSIDE the tool
# ---------------------------------------------------------------------------

def _approve_then_send(to: str, subject: str, body: str, in_reply_to: str = "") -> str:
    """Pause the graph, show the REAL draft to the human, send only if they type 'y'.

    On resume, the calling tool runs again from its first line and interrupt()
    returns the human's answer instead of pausing. So: NO side effects before
    this point (send_email is only called after the answer).
    """
    answer = interrupt(
        {"to": to, "subject": subject, "body": body, "is_reply": bool(in_reply_to)}
    )
    if str(answer).strip().lower() != "y":
        return "CANCELLED by the user. The email was NOT sent."
    try:
        send_email(to, subject, body, in_reply_to=in_reply_to or None)
    except Exception as exc:
        return f"FAILED to send: {exc}"
    return f"SENT to {to}."


@tool(parse_docstring=True)
def draft_email(to: str, subject: str, body: str) -> str:
    """Write a NEW email (not a reply) and ask the user to approve sending it.

    The user sees the draft and decides. The result says whether it was SENT
    or CANCELLED. Only use a recipient address the user explicitly gave you.

    Args:
        to: Recipient email address, exactly as the user gave it.
        subject: Short subject line.
        body: The full email text, including greeting and sign-off.
    """
    if not is_valid_email(to):
        return f"'{to}' is not a valid email address. Ask the user for the correct one."
    return _approve_then_send(to, subject, body)


@tool(parse_docstring=True)
def draft_reply(uid: str, body: str) -> str:
    """Write a REPLY to an existing email and ask the user to approve sending it.

    The recipient and subject come from the original email automatically. The
    user sees the draft and decides. The result says whether it was SENT or CANCELLED.

    Args:
        uid: The uid of the email to reply to (from list_emails).
        body: The full reply text, including greeting and sign-off.
    """
    original = fetch_email_by_uid(str(uid))  # runs again on resume: harmless (read-only)
    if original is None:
        return f"No email with uid {uid}."
    subject = original.subject
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"
    return _approve_then_send(original.sender, subject, body, original.message_id)


TOOLS = [list_emails, summarize_email, summarize_latest_emails, draft_email, draft_reply]
