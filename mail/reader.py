"""Read emails from Gmail over IMAP."""

from dataclasses import dataclass
from datetime import datetime
import html2text
from imap_tools import AND, MailBox
from config import settings


@dataclass
class Email:
    """A clean, library-independent email that the rest of the project uses."""

    uid: str         
    sender: str       
    subject: str
    date: datetime
    body: str
    is_read: bool
    message_id: str = ""   # e.g. "<abc123@mail.gmail.com>", replies point to it (threading)


def html_to_text(html: str) -> str:
    """Convert an HTML email body into readable plain text."""
    converter = html2text.HTML2Text()
    converter.ignore_images = True
    converter.ignore_links = True   # tracking links are noise for the LLM
    converter.body_width = 0        # don't hard-wrap lines
    return converter.handle(html)


def fetch_emails(limit:int = 5, unread_only: bool=False) -> list[Email]:
    """Return the newest `limit` emails from INBOX, optionally only unread ones."""
    criteria = AND(seen=False) if unread_only else "ALL"
    with _connect() as mailbox:
        return [
            _to_email(msg)
            for msg in mailbox.fetch(
                criteria=criteria, limit=limit, reverse=True, mark_seen=False
            )
        ]


def fetch_email_by_uid(uid: str) -> Email | None:
    """Return one email by its IMAP UID, or None if it doesn't exist."""
    with _connect() as mailbox:
        for msg in mailbox.fetch(criteria=AND(uid=uid), mark_seen=False):
            return _to_email(msg)
    return None


def _connect() -> MailBox:
    """Log in to Gmail and open INBOX. Use it with `with`, so it always logs out."""
    return MailBox(settings.imap_host).login(
        settings.email_address,
        settings.app_password,
        initial_folder="INBOX",
    )

def _to_email(msg) -> Email:
    """Convert an imap-tools message into our own Email dataclass."""
    body = msg.text if msg.text.strip() else html_to_text(msg.html)
    return Email(
        uid=msg.uid,
        sender=msg.from_,
        subject=msg.subject,
        date=msg.date,
        body=body.strip(),
        is_read="\\Seen" in msg.flags,
        # msg.headers maps lower-case header names to tuples of values
        message_id=msg.headers.get("message-id", ("",))[0].strip(),
    )