"""LangChain chat model for the LangGraph agent (Step 5).

This replaces, for the graph, what llm/client.py does by hand: ChatGroq and
ChatOllama share one interface (.invoke, .bind_tools), so the rest of the
graph doesn't care which provider is used.
"""

from config import settings


def get_chat_model():
    """Return the chat model chosen by LLM_PROVIDER in .env."""
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,  # tool choice should be predictable
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=0,
        num_ctx=8192,  # same reason as in client.py: Ollama's default is small
    )
