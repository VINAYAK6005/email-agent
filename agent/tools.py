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

from agent.drafts import add_draft
from llm.summarizer import summarize_email as _summarize
from mail.reader import fetch_email_by_uid, fetch_emails
from mail.sender import is_valid_email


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


def draft_email(to: str, subject: str, body: str) -> str:
    """Create a draft of a NEW email. It is NOT sent: the user must approve it."""
    if not is_valid_email(to):
        return json.dumps({"error": f"'{to}' is not a valid email address. "
                                    "Ask the user for the correct address."})
    draft = add_draft(to=to, subject=subject, body=body)
    return json.dumps({"draft_id": draft.id, "status": "waiting for the user's approval"})


def draft_reply(uid: str, body: str) -> str:
    """Create a draft REPLY to an email. It is NOT sent: the user must approve it.

    The recipient, subject and threading header come from the ORIGINAL email,
    not from the model, so the model can't mistype or change the address.
    """
    original = fetch_email_by_uid(str(uid))
    if original is None:
        return json.dumps({"error": f"No email with uid {uid}"})

    subject = original.subject
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"

    draft = add_draft(to=original.sender, subject=subject, body=body,
                      in_reply_to=original.message_id)
    return json.dumps({"draft_id": draft.id, "to": draft.to, "subject": draft.subject,
                       "status": "waiting for the user's approval"})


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

DRAFT_EMAIL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "draft_email",
        "description": (
            "Create a draft of a NEW email (not a reply). The draft is shown to the "
            "user, who decides whether to send it; this tool never sends anything. "
            "Only use a recipient address the user explicitly gave you; never guess one."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address, exactly as the user gave it."},
                "subject": {"type": "string", "description": "Short subject line."},
                "body": {"type": "string", "description": "The full email text, including greeting and sign-off."},
            },
            "required": ["to", "subject", "body"],
        },
    },
}

DRAFT_REPLY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "draft_reply",
        "description": (
            "Create a draft REPLY to an existing email, found by its uid. The recipient "
            "and subject are taken from the original email automatically. The draft is "
            "shown to the user, who decides whether to send it; this tool never sends anything."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "uid": {"type": "string", "description": "The uid of the email to reply to (from list_emails)."},
                "body": {"type": "string", "description": "The full reply text, including greeting and sign-off."},
            },
            "required": ["uid", "body"],
        },
    },
}


# ---------------------------------------------------------------------------
# 3. What the agent loop uses
# ---------------------------------------------------------------------------

# Sent to the model, so it knows which tools exist.
TOOLS = [
    LIST_EMAILS_SCHEMA,
    SUMMARIZE_EMAIL_SCHEMA,
    SUMMARIZE_LATEST_EMAILS_SCHEMA,
    DRAFT_EMAIL_SCHEMA,
    DRAFT_REPLY_SCHEMA,
]

# Used by OUR code to find the Python function for a tool name the model picks.
TOOL_FUNCTIONS = {
    "list_emails": list_emails,
    "summarize_email": summarize_email,
    "summarize_latest_emails": summarize_latest_emails,
    "draft_email": draft_email,
    "draft_reply": draft_reply,
}
