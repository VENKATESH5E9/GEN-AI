"""LangChain chat-model factory.

All supported providers expose an OpenAI-compatible Chat Completions API with tool calling,
so ``ChatOpenAI`` with a custom ``base_url`` is used for every provider.
"""
from __future__ import annotations

from .config import Settings


class MissingKeyError(RuntimeError):
    pass


class DailyLimitError(RuntimeError):
    """The provider's per-day quota is exhausted; retrying now will not help."""


def build_chat_model(settings: Settings):
    from langchain_openai import ChatOpenAI

    if not settings.api_key:
        raise MissingKeyError(
            f"No API key for provider '{settings.provider}'. Put it in the .env file (see .env.example) "
            f"or enter it in the app sidebar.")
    extra = {}
    if settings.provider == "groq" and settings.model.startswith("openai/gpt-oss"):
        extra["reasoning_effort"] = "low"  # keeps latency and token use down
    return ChatOpenAI(model=settings.model, api_key=settings.api_key, base_url=settings.base_url,
                      temperature=settings.temperature, max_tokens=settings.max_tokens, timeout=90,
                      max_retries=6, extra_body=extra or None)


def is_daily_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return ("rate" in msg or "429" in msg) and ("per day" in msg or "tpd" in msg or "rpd" in msg)
