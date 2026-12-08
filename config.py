"""Load settings from the .env file in one place.

Every other module does `from config import settings` instead of reading
os.environ directly, so a missing value fails early with a clear message.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # reads .env in the current folder into os.environ


def _require(name: str) -> str:
    """Return an environment variable, or stop with a helpful error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name} in .env (see .env.example)")
    return value


@dataclass(frozen=True)
class Settings:
    email_address: str
    app_password: str
    imap_host: str
    smtp_host: str
    smtp_port: int
    ollama_host: str
    ollama_model: str
    llm_provider: str        # "ollama" (local) or "groq" (cloud)
    groq_api_key: str
    groq_model: str


_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if _provider not in {"ollama", "groq"}:
    raise RuntimeError(f'LLM_PROVIDER must be "ollama" or "groq", not "{_provider}"')

settings = Settings(
    email_address=_require("EMAIL_ADDRESS"),
    # Google shows App Passwords as "abcd efgh ijkl mnop": strip the spaces.
    app_password=_require("APP_PASSWORD").replace(" ", ""),
    imap_host=os.getenv("IMAP_HOST", "imap.gmail.com"),
    smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com"),
    smtp_port=int(os.getenv("SMTP_PORT", "587")),
    ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    llm_provider=_provider,
    # The Groq key is only required when Groq is the chosen provider.
    groq_api_key=_require("GROQ_API_KEY") if _provider == "groq" else os.getenv("GROQ_API_KEY", ""),
    groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
)
