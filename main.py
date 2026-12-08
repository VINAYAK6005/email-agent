"""Command-line entry point for the email agent.

    python main.py          -> chat with the agent (Step 3: tool calling)
    python main.py digest   -> summarize the latest emails (Step 2)
"""

import sys

from agent.loop import new_conversation, run_agent
from llm.summarizer import summarize_email
from mail.reader import fetch_emails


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


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        digest()
    else:
        chat()
