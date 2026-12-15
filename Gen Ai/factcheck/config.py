"""Runtime configuration.

Values come from environment variables, optionally loaded from a local ``.env``
file (git-ignored). Nothing secret is written to disk by this package.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Every provider below speaks the OpenAI Chat Completions protocol (with tool calling),
# so one LangChain chat model class (ChatOpenAI + base_url) covers all of them.
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-20b",
        "models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro"],
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o"],
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": "OLLAMA_API_KEY",  # ignored by Ollama
        "default_model": "factcheck-qwen3-4b",  # built from ./Modelfile (qwen3:4b-instruct, 8K context)
        "models": ["factcheck-qwen3-4b", "llama3.1:8b", "qwen2.5:7b"],
    },
}


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    temperature: float = 0.0
    max_tokens: int = 1024
    # agent limits
    max_model_calls: int = 6     # LLM calls per claim inside the agent loop
    results_per_tool: int = 4    # results returned by each tool call
    snippet_chars: int = 600     # characters kept per result (controls token use)

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{self.provider}'. Choose from {list(PROVIDERS)}")
        if not self.model:
            self.model = PROVIDERS[self.provider]["default_model"]

    @property
    def base_url(self) -> str:
        return os.getenv("LLM_BASE_URL", PROVIDERS[self.provider]["base_url"])

    @property
    def api_key(self) -> str | None:
        key = os.getenv(PROVIDERS[self.provider]["key_env"])
        if self.provider == "ollama":
            return key or "ollama"
        return key
