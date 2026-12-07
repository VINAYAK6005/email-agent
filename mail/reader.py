"""Read emails from Gmail over IMAP."""

from dataclasses import dataclass
from datetime import datetime

import html2text
from imap_tools import AND, MailBox

from config import settings


@dataclass
class Email:
    """A clean, library-independent email that the rest of the project uses."""

    uid: str          # IMAP UID, used later to say "reply to email <uid>"
    sender: str       # e.g. "someone@example.com"
    subject: str
    date: datetime
    body: str         # plain text, ready to give to an LLM
    is_read: bool


def html_to_text(html: str) -> str:
    """Convert an HTML email body into readable plain text."""
    converter = html2text.HTML2Text()
    converter.ignore_images = True
    converter.ignore_links = True   # tracking links are noise for the LLM
    converter.body_width = 0        # don't hard-wrap lines
    return converter.handle(html)


def fetch_emails(limit:int = 5, unread_only: bool=False) -> list[Email]:
    """Return the newest `limit` emails from INBOX, optionally only unread ones."""
    emails = []

    with MailBox(settings.imap_host).login(
                   settings.email_address, 
                   settings.app_password, 
                   initial_folder="INBOX"
               ) as mailbox:
        criteria = AND(seen=False) if unread_only else "ALL"
        for msg in mailbox.fetch(criteria=criteria, limit=limit, reverse=True, mark_seen=False):
            if msg.text.strip():
                body = msg.text
            else:
                body = html_to_text(msg.html)
            emails.append(
                Email(
                    uid=msg.uid,
                    sender=msg.from_,
                    subject=msg.subject,
                    date=msg.date,
                    body=body.strip(),
                    is_read="\\Seen" in msg.flags,
                )
            )

    return emails