"""Save emails to the Gmail Drafts folder (Step 6), WITHOUT sending them.

Used by the MCP server: any MCP client (Claude Code, Claude Desktop, ...)
can prepare an email, but only the user can send it, from Gmail itself.

How: IMAP APPEND puts a complete message into a folder. With the \\Draft
flag in the Drafts folder, Gmail shows it as a normal, editable draft.
"""

from datetime import datetime

from imap_tools import MailMessageFlags

from mail.reader import _connect
from mail.sender import build_message


def save_draft(to: str, subject: str, body: str, in_reply_to: str | None = None) -> None:
    """Build the email and store it in Gmail's Drafts folder. Nothing is sent."""
    msg = build_message(to, subject, body, in_reply_to)  # validates the address too

    with _connect() as mailbox:
        # The Drafts folder name depends on the account language ("[Gmail]/Drafts",
        # "[Gmail]/Entwürfe", ...), so find it by its special-use flag instead.
        drafts = next(f.name for f in mailbox.folder.list() if "\\Drafts" in f.flags)
        mailbox.append(
            msg.as_bytes(),
            folder=drafts,
            dt=datetime.now().astimezone(),
            flag_set=[MailMessageFlags.DRAFT],
        )
