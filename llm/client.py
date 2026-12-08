"""One place for every LLM call, with two interchangeable providers.

    LLM_PROVIDER=ollama  -> local model via Ollama (private, slower)
    LLM_PROVIDER=groq    -> cloud model via Groq   (fast, email content leaves the laptop)

The two APIs differ in small ways (see the table in each function). This file
hides those differences: the rest of the project gets the SAME result shape
whichever provider is used, so nothing else has to change.
"""

import json
from dataclasses import dataclass, field

from config import settings

# --- Provider clients, created once at import time -------------------------
if settings.llm_provider == "groq":
    from groq import Groq

    _groq = Groq(api_key=settings.groq_api_key)  # retries 429 rate limits automatically
    MODEL = settings.groq_model
else:
    from ollama import Client

    _ollama = Client(host=settings.ollama_host)
    MODEL = settings.ollama_model


# --- Provider-independent result types --------------------------------------

@dataclass
class ToolCall:
    id: str              # Groq links each result to its call by id; Ollama has none
    name: str            # e.g. "list_emails"
    arguments: dict      # e.g. {"limit": 3, "unread_only": True}  (always a dict)


@dataclass
class Reply:
    content: str                                   # text answer ("" when only calling tools)
    tool_calls: list[ToolCall] = field(default_factory=list)
    history_message: dict = field(default_factory=dict)  # append THIS to `messages`


# --- Plain chat (used by the summarizer) ------------------------------------

def chat(messages: list[dict], temperature: float = 0.2, num_ctx: int = 8192) -> str:
    """Send messages and return the reply text.

    temperature: 0 = predictable, 1 = creative. Low for summaries.
    num_ctx:     Ollama only: context window in tokens. Ollama's default is
                 small and silently cuts off long input. Groq models have a
                 large fixed context, so it is ignored there.
    """
    if settings.llm_provider == "groq":
        response = _groq.chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature
        )
        return (response.choices[0].message.content or "").strip()

    response = _ollama.chat(
        model=MODEL,
        messages=messages,
        options={"temperature": temperature, "num_ctx": num_ctx},
    )
    return response.message.content.strip()


# --- Chat with tools (used by the agent loop) -------------------------------

def chat_with_tools(messages: list[dict], tools: list[dict], num_ctx: int = 8192) -> Reply:
    """Send messages plus tool schemas; return a Reply (text and/or tool calls).

    Differences this function hides:
                         Ollama                    Groq (OpenAI-style)
        arguments        already a dict            a JSON *string*
        call id          none                      "call_abc123"
        reply object     ollama Message            choices[0].message

    temperature is 0: picking a tool and its arguments should be predictable.
    """
    if settings.llm_provider == "groq":
        response = _groq.chat.completions.create(
            model=MODEL, messages=messages, tools=tools, tool_choice="auto", temperature=0
        )
        msg = response.choices[0].message
        calls = [
            ToolCall(id=c.id, name=c.function.name,
                     arguments=json.loads(c.function.arguments or "{}"))
            for c in (msg.tool_calls or [])
        ]
        history = {"role": "assistant", "content": msg.content or ""}
        if calls:
            history["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in calls
            ]
        return Reply(content=msg.content or "", tool_calls=calls, history_message=history)

    response = _ollama.chat(
        model=MODEL, messages=messages, tools=tools,
        options={"temperature": 0, "num_ctx": num_ctx},
    )
    msg = response.message
    calls = [
        ToolCall(id="", name=c.function.name, arguments=dict(c.function.arguments))
        for c in (msg.tool_calls or [])
    ]
    history = {"role": "assistant", "content": msg.content or ""}
    if calls:
        history["tool_calls"] = [
            {"function": {"name": c.name, "arguments": c.arguments}} for c in calls
        ]
    return Reply(content=msg.content or "", tool_calls=calls, history_message=history)


def tool_result_message(call: ToolCall, result: str) -> dict:
    """Build the message that gives a tool's result back to the model.

    Groq needs tool_call_id (which call this answers); Ollama uses tool_name.
    """
    if settings.llm_provider == "groq":
        return {"role": "tool", "tool_call_id": call.id, "content": result}
    return {"role": "tool", "tool_name": call.name, "content": result}
