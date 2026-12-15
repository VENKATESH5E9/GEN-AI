"""LangChain chat-model factory.

All supported providers expose an OpenAI-compatible Chat Completions API with tool calling,
so ``ChatOpenAI`` with a custom ``base_url`` is used for every provider.
"""
from __future__ import annotations

import time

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
    local = settings.provider == "ollama"  # CPU inference is slow, but never rate limited
    return ChatOpenAI(model=settings.model, api_key=settings.api_key, base_url=settings.base_url,
                      temperature=settings.temperature, max_tokens=settings.max_tokens, timeout=900 if local else 90,
                      max_retries=1 if local else 6, extra_body=extra or None)


def is_daily_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return ("rate" in msg or "429" in msg) and ("per day" in msg or "tpd" in msg or "rpd" in msg)


def check_with_retry(checker, claim: str, attempts: int = 3, wait: float = 2.0):
    """Run ``checker.check`` again if the model produced a malformed tool call or the API failed.

    Returns ``(CheckResult, failed_attempts)``. A daily-quota error is raised at once, and the last
    error is raised when every attempt fails, so the caller can record the claim as an ERROR.
    """
    for i in range(attempts):
        try:
            return checker.check(claim), i
        except Exception as e:  # noqa: BLE001
            if is_daily_limit(e) or i == attempts - 1:
                raise
            time.sleep(wait)
