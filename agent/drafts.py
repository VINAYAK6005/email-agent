"""Drafts waiting for the user's approval.

The safety design of Step 4:

    model ──(draft_email / draft_reply tool)──► PENDING  ──► main.py shows it
                                                             and asks [y/N]
                                                                 │
                                          only on "y" ──► mail.sender.send_email()

The model has NO tool that sends. It can only add drafts here. Sending
happens in main.py, in plain Python, after a human types "y". No prompt
injection or model mistake can skip that step, because it isn't the
model's decision.
"""

from dataclasses import dataclass
from itertools import count


@dataclass
class Draft:
    id: str
    to: str
    subject: str
    body: str
    in_reply_to: str = ""   # Message-ID of the email being answered ("" = new email)


PENDING: dict[str, Draft] = {}   # draft id -> Draft, in creation order
_ids = count(1)


def add_draft(to: str, subject: str, body: str, in_reply_to: str = "") -> Draft:
    """Store a new draft and return it."""
    draft = Draft(id=f"d{next(_ids)}", to=to.strip(), subject=subject.strip(),
                  body=body.strip(), in_reply_to=in_reply_to)
    PENDING[draft.id] = draft
    return draft


def take_pending() -> list[Draft]:
    """Return all waiting drafts and clear the waiting room."""
    drafts = list(PENDING.values())
    PENDING.clear()
    return drafts
