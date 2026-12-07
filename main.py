"""Command-line entry point for the email agent.

Step 1: list the latest emails.  Run:  python main.py
"""

from mail.reader import fetch_emails
from llm.summarizer import summarize_email

def main() -> None:
    emails = fetch_emails(limit=3)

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
        # Only show the start of the body for now
        # preview = email.body[:300]
        # print(preview + ("..." if len(email.body) > 300 else ""))
        print(summarize_email(email))
    print("=" * 70)
    print(f"{len(emails)} email(s)")


if __name__ == "__main__":
    main()
