"""Command-line entry point for the email agent.

    python main.py          -> chat with the LangGraph agent (Step 5)
    python main.py mcp      -> same agent, read tools loaded from the MCP server (Step 6)
    python main.py classic  -> chat with the hand-built agent loop (Steps 3-4)
    python main.py digest   -> summarize the latest emails (Step 2)
"""

import asyncio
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


async def chat_graph(use_mcp: bool = False) -> None:
    """Steps 5-6: a conversation with the LangGraph agent.

    use_mcp=False: read tools are local Python functions (Step 5).
    use_mcp=True:  read tools come from our MCP server (Step 6b); the draft
                   tools (which ask you and can send) stay local.
    """
    from graph_agent.graph import build_graph  # imported here so `classic`/`digest` don't need LangGraph

    if not use_mcp:
        await chat_loop(build_graph(), "Email agent (LangGraph)")
        return

    from graph_agent.mcp_tools import mcp_read_tools
    from graph_agent.tools import draft_email, draft_reply

    async with mcp_read_tools() as read_tools:  # the MCP server runs inside this block
        print(f"Connected to MCP server. Tools: {[t.name for t in read_tools]}")
        app = build_graph(read_tools + [draft_email, draft_reply])
        await chat_loop(app, "Email agent (LangGraph + MCP)")


async def chat_loop(app, title: str) -> None:
    """The chat: ask, run the graph, handle approval pauses, print the answer."""
    from langgraph.types import Command  # used to resume a paused graph

    # thread_id = which conversation's memory to use. recursion_limit = max graph
    # steps per question (replaces MAX_STEPS from Step 3).
    config = {"configurable": {"thread_id": "cli-session"}, "recursion_limit": 12}
    print(f"{title}. Ask about your inbox. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        # Only the NEW message is sent: the checkpointer remembers the rest.
        graph_input = {"messages": [{"role": "user", "content": user_input}]}
        answer, pauses = await run_until_pause(app, graph_input, config)

        # The graph may pause for approval (possibly several times): ask, then resume.
        while pauses:
            decisions = {}
            for pause in pauses:
                show_draft(pause.value)                       # the REAL draft (a dict)
                decisions[pause.id] = input("Send this email? [y/N]: ").strip().lower()
            answer, pauses = await run_until_pause(app, Command(resume=decisions), config)

        print(f"Agent: {answer}\n")


async def run_until_pause(app, graph_input, config) -> tuple[str, list]:
    """Run the graph until it finishes OR pauses. Returns (answer, pauses).

    stream(..., stream_mode="updates") yields {node_name: update} after each
    node runs, so we can show the agent's steps as they happen. A pause shows
    up as the special key "__interrupt__", holding Interrupt objects:
        pause.value -> what interrupt() was given (here: the draft dict)
        pause.id    -> which interrupt it is (used to resume the right one)
    """
    answer, pauses = "", []
    # astream = async stream: needed because MCP tools are async.
    async for update in app.astream(graph_input, config, stream_mode="updates"):
        for node, data in update.items():
            if node == "__interrupt__":
                pauses.extend(data)
            elif node == "agent":
                reply = data["messages"][-1]
                for call in reply.tool_calls:
                    print(f"  [tool] {call['name']}({call['args']})")
                if not reply.tool_calls:
                    answer = reply.content
    return answer, pauses


def show_draft(draft: dict) -> None:
    """Print the real draft that will be sent: never the model's description of it."""
    print("\n" + "=" * 20 + " DRAFT (review before sending) " + "=" * 20)
    print(f"To:      {draft['to']}")
    print(f"Subject: {draft['subject']}")
    if draft.get("is_reply"):
        print("Reply:   yes (will appear in the original conversation)")
    print("-" * 70)
    print(draft["body"])
    print("=" * 70)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "graph"
    if mode == "digest":
        digest()
    elif mode == "classic":
        chat()
    else:
        # asyncio.run() starts the event loop that runs async code (await, async for).
        asyncio.run(chat_graph(use_mcp=(mode == "mcp")))
