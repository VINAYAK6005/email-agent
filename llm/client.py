"""Thin wrapper around the local Ollama server.

Every LLM call in the project goes through chat(), so the model name,
temperature and context size are set in one place.
"""

from ollama import Client

from config import settings

_client = Client(host=settings.ollama_host)


def chat(messages: list[dict], temperature: float = 0.5, num_ctx: int = 8192) -> str:
    """Send a list of {"role": ..., "content": ...} messages and return the reply text.

    temperature: 0 = predictable, 1 = creative. Low for summaries.
    num_ctx:     context window in tokens (prompt + email + answer must fit).
                 Ollama's default is small and silently cuts off long input.
    """
    response = _client.chat(
        model=settings.ollama_model,
        messages=messages,
        options={"temperature": temperature, "num_ctx": num_ctx},
    )
    return response.message.content.strip()
