"""Tools the LLM can call.

A tool has two parts:
  1. A normal Python function that does the work.
  2. A JSON schema that DESCRIBES the function to the model:
     its name, what it does, and what arguments it takes.

The model never runs code. It only reads the schemas and replies:
"please call list_emails with {"limit": 3}". OUR code runs the function
and sends the result back. That's all "tool calling" is.

Tool functions return strings (JSON text), because the result goes back to
the model as the content of a message.
"""

import json

from llm.summarizer import summarize_email as _summarize
from mail.reader import fetch_email_by_uid, fetch_emails


# ---------------------------------------------------------------------------
# 1. The Python functions
# ---------------------------------------------------------------------------

def list_emails(limit: int = 5, unread_only: bool = False) -> str:
    """List the newest emails: metadata only, no bodies (keeps the context small)."""
    limit = max(1, min(int(limit), 20))  
    emails = fetch_emails(limit=limit, unread_only=unread_only)
    return json.dumps(
        [
            {
                "uid": e.uid,
                "from": e.sender,
                "subject": e.subject,
                "date": f"{e.date:%Y-%m-%d %H:%M}",
                "read": e.is_read,
            }
            for e in emails
        ]
    )

def summarize_latest_emails(limit: int = 5, unread_only: bool = False) -> str:
    """Fetch the newest emails and summarize each one, in a single tool call."""
    limit = max(1, min(int(limit), 10))   
    emails = fetch_emails(limit=limit, unread_only=unread_only)
    email_summaries = []
    for email in emails:
        summary = _summarize(email)
        email_summaries.append({
            "uid": email.uid,
            "from": email.sender,
            "subject": email.subject,
            "read": email.is_read,
            "summary": summary
        })
    # TODO: return json.dumps(the list)
    return json.dumps(email_summaries)

def summarize_email(uid: str) -> str:
    """Summarize one email, found by its UID."""
    email = fetch_email_by_uid(str(uid))
    if email is None:
        return json.dumps({"error": f"No email with uid {uid}"})
    return json.dumps(
        {"uid": email.uid, "from": email.sender, "subject": email.subject,
         "summary": _summarize(email)}
    )


# 2. The schemas the model reads (JSON Schema format)

LIST_EMAILS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_emails",
        "description": (
            "List the newest emails (uid, sender, subject, date, read status). "
            "Returns metadata only, NOT the email content: to know what an email "
            "says, call summarize_email with its uid."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "How many emails to return (1-20). Default 5.",
                },
                "unread_only": {
                    "type": "boolean",
                    "description": "True to return only unread emails.",
                },
            },
            "required": [],
        },
    },
}

SUMMARIZE_LATEST_EMAILS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "summarize_latest_emails",
        "description": (
            "Fetch the newest emails and summarize each one. "
            "Returns a list of email summaries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "How many emails to return (1-10). Default 5.",
                },
                "unread_only": {
                    "type": "boolean",
                    "description": "True to return only unread emails.",
                },
            },
            "required": [],
        },
    },
}

SUMMARIZE_EMAIL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "summarize_email",
        "description": (
            "Summarize the content of one email, found by its UID. "
            "Use it when the user asks what an email says; you need a uid from list_emails."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "uid": {
                    "type": "string",
                    "description": "The UID of the email to summarize.",
                },
            },
            "required": ["uid"],
        },
    }
}


# ---------------------------------------------------------------------------
# 3. What the agent loop uses
# ---------------------------------------------------------------------------

# Sent to the model, so it knows which tools exist.
TOOLS = [LIST_EMAILS_SCHEMA, SUMMARIZE_EMAIL_SCHEMA, SUMMARIZE_LATEST_EMAILS_SCHEMA]

# Used by OUR code to find the Python function for a tool name the model picks.
TOOL_FUNCTIONS = {
    "list_emails": list_emails,
    "summarize_email": summarize_email,
    "summarize_latest_emails": summarize_latest_emails,
}
