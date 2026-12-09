"""Command-line entry point for the email agent.

    python main.py          -> chat with the agent (Step 3: tool calling)
    python main.py digest   -> summarize the latest emails (Step 2)
"""

import sys

from agent.loop import new_conversation, run_agent
from llm.summarizer import summarize_email
from mail.reader import fetch_emails
from agent.drafts import take_pending
from mail.sender import send_email


def digest(limit: int = 3) -> None:
    """Step 2: fetch the latest emails and print a summary of each."""
    emails = fetch_emails(limit=limit)
    if not emails:
        print("No emails found.")
        return

    for email in emails:
        print("=" * 70)
        print(f"UID:     {email.uid}")
        print(f"From:    {email.sender}")
        print(f"Date:    {email.date:%Y-%m-%d %H:%M}")
        print(f"Subject: {email.subject}")
        print(f"Status:  {'read' if email.is_read else 'UNREAD'}")
        print("-" * 70)
        print(summarize_email(email))
    print("=" * 70)
    print(f"{len(emails)} email(s)")


def chat() -> None:
    """Step 3: a conversation with the tool-calling agent."""
    print("Email agent. Ask about your inbox. Type 'exit' to quit.\n")
    messages = new_conversation()  # kept across questions = the agent's memory

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C
            print()
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        answer = run_agent(messages, user_input)
        print(f"Agent: {answer}\n")
        review_drafts(messages)  # show any pending drafts and send if the user types "y"

def review_drafts(messages: list) -> None:
    """Show each pending draft, send it only if the user types 'y'."""
    for draft in take_pending():
        print("\n" + "=" * 20 + " DRAFT (review before sending) " + "=" * 20)
        print(f"To:      {draft.to}")
        print(f"Subject: {draft.subject}")
        if draft.in_reply_to:
            print("Reply:   yes (will appear in the original conversation)")
        print("-" * 70)
        print(draft.body)
        print("=" * 70)
        answer = input("Send this email? [y/N]: ").strip().lower()
        if answer == "y":
            try:
                send_email(draft.to, draft.subject, draft.body,
                           in_reply_to=draft.in_reply_to or None)
                outcome = f"Draft {draft.id} was SENT to {draft.to}."
            except Exception as exc:
                outcome = f"Draft {draft.id} FAILED to send: {exc}"
        else:
            outcome = f"Draft {draft.id} was CANCELLED by the user. It was not sent."
        print(outcome)
        messages.append({"role": "user", "content": f"[Note from the app, not typed by the user] {outcome}"})
        


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        digest()
    else:
        chat()
