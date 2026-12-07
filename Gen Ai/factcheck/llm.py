"""OpenAI-compatible chat client with retries, JSON parsing, usage tracking and a disk cache.

The cache makes evaluation resumable: if a run stops halfway (for example on a
free-tier rate limit), re-running the same command reuses every answer already
received instead of calling the API again.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import CACHE_DIR, Settings


class LLMError(RuntimeError):
    pass


class DailyLimitError(LLMError):
    """The provider's per-day quota is used up; waiting a few seconds will not help."""


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cache_hits: int = 0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds
        self.cache_hits += other.cache_hits

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates code fences and prose)."""
    if not text:
        raise ValueError("empty reply")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning traces (e.g. Qwen3)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError(f"no JSON object in reply: {text[:200]!r}")


class ChatLLM:
    def __init__(self, settings: Settings, use_cache: bool = True, max_retries: int = 6):
        self.s = settings
        self.use_cache = use_cache
        self.max_retries = max_retries
        self._client = None
        self._json_mode = True
        self.cache_file: Path = CACHE_DIR / "llm_cache.jsonl"
        self._cache: dict[str, dict] = {}
        if use_cache and self.cache_file.exists():
            with open(self.cache_file, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                        self._cache[row["key"]] = row
                    except (json.JSONDecodeError, KeyError):
                        continue

    # ------------------------------------------------------------------ client
    @property
    def client(self):
        if self._client is None:
            if not self.s.api_key:
                raise LLMError(
                    f"No API key for provider '{self.s.provider}'. Put it in the .env file "
                    f"(see .env.example) or enter it in the app sidebar."
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self.s.api_key, base_url=self.s.base_url, timeout=60)
        return self._client

    def _extra(self) -> dict:
        # gpt-oss models on Groq accept a reasoning-effort hint; low keeps latency and tokens down.
        if self.s.provider == "groq" and self.s.model.startswith("openai/gpt-oss"):
            return {"reasoning_effort": "low"}
        return {}

    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps([self.s.provider, self.s.model, self.s.temperature, messages], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # -------------------------------------------------------------------- call
    def chat(self, messages: list[dict]) -> tuple[str, Usage]:
        key = self._key(messages)
        if self.use_cache and key in self._cache:
            row = self._cache[key]
            return row["text"], Usage(cache_hits=1, prompt_tokens=row.get("pt", 0),
                                      completion_tokens=row.get("ct", 0))

        from openai import APIConnectionError, APITimeoutError, BadRequestError, RateLimitError, InternalServerError

        delay = 2.0
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            kwargs = dict(model=self.s.model, messages=messages, temperature=self.s.temperature,
                          max_tokens=self.s.max_tokens)
            if self._json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            extra = self._extra()
            if extra:
                kwargs["extra_body"] = extra
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except BadRequestError as e:
                # Some models/providers reject JSON mode or extra params: fall back once.
                if self._json_mode:
                    self._json_mode = False
                    last_err = e
                    continue
                raise LLMError(str(e)) from e
            except RateLimitError as e:
                last_err = e
                msg = str(e).lower()
                if "per day" in msg or "tpd" in msg or "rpd" in msg:
                    raise DailyLimitError(
                        "Daily quota reached for this model. Answers so far are cached; "
                        "run the same command again tomorrow to continue.") from e
                wait = delay
                try:
                    ra = e.response.headers.get("retry-after")
                    if ra:
                        wait = max(wait, float(ra))
                except Exception:
                    pass
                time.sleep(wait + random.random())
                delay = min(delay * 2, 60)
                continue
            except (APIConnectionError, APITimeoutError, InternalServerError) as e:
                last_err = e
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            elapsed = time.perf_counter() - t0
            text = resp.choices[0].message.content or ""
            u = resp.usage
            usage = Usage(calls=1, seconds=elapsed,
                          prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
                          completion_tokens=getattr(u, "completion_tokens", 0) or 0)
            if self.use_cache and text:
                row = {"key": key, "text": text, "pt": usage.prompt_tokens, "ct": usage.completion_tokens}
                self._cache[key] = row
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            return text, usage
        raise LLMError(f"LLM call failed after {self.max_retries} attempts: {last_err}")

    def chat_json(self, messages: list[dict]) -> tuple[dict, Usage]:
        """Call the model and parse a JSON object; one repair attempt on malformed output."""
        text, usage = self.chat(messages)
        try:
            return parse_json(text), usage
        except (ValueError, json.JSONDecodeError):
            repair = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your reply was not valid JSON. Reply again with only the JSON object."},
            ]
            text2, usage2 = self.chat(repair)
            usage.add(usage2)
            return parse_json(text2), usage


@dataclass
class ScriptedLLM:
    """Deterministic stand-in used only by the unit tests (never for reported results)."""

    replies: list[dict] = field(default_factory=list)
    seen: list[list[dict]] = field(default_factory=list)

    def chat_json(self, messages: list[dict]) -> tuple[dict, Usage]:
        self.seen.append(messages)
        reply = self.replies.pop(0) if self.replies else {"action": "verdict", "label": "NOT_ENOUGH_INFO"}
        return reply, Usage(calls=1)
