"""Send emails from Gmail over SMTP.

Step 4 of the email agent. IMPORTANT: nothing in the agent calls this
directly. The model can only create drafts; send_email() runs only after
the user confirms in main.py.
"""

import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import make_msgid

from config import settings

# Simple sanity check for an address like name@example.com (not a full RFC check).
_EMAIL_RE = re.compile(r"^[^@\s<>,;]+@[^@\s<>,;]+\.[A-Za-z]{2,}$")


def is_valid_email(address: str) -> bool:
    """True if `address` looks like a single, normal email address."""
    return bool(_EMAIL_RE.match(address.strip()))


def build_message(
    to: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
) -> EmailMessage:
    """Build (but don't send) a plain-text email. Used for sending AND for Gmail drafts."""
    if not is_valid_email(to):
        raise ValueError(f"Invalid email address: {to}")

    msg = EmailMessage()
    msg["From"] = settings.email_address
    msg["To"] = to
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain="gmail.com")
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body)
    return msg


def send_email(
    to: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
) -> str:
    """Send a plain-text email and return its Message-ID."""
    msg = build_message(to, subject, body, in_reply_to)

    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        smtp.login(settings.email_address, settings.app_password)
        smtp.send_message(msg)

    return msg["Message-ID"]

# ---------------------------------------------------------------------------
# Manual test:  python -m mail.sender
# Sends a test email to YOURSELF, after you confirm. This is the confirmation
# gate in its simplest form: the program stops and waits for a human.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    to = settings.email_address
    subject = "Test from my email agent"
    body = "Hello! This email was sent by my Python email agent over SMTP."

    print(f"To:      {to}\nSubject: {subject}\n\n{body}\n")
    if input("Send this test email? [y/N]: ").strip().lower() == "y":
        message_id = send_email(to, subject, body)
        print(f"Sent ✅  Message-ID: {message_id}")
    else:
        print("Cancelled. Nothing was sent.")
