"""Runtime configuration.

Values are read from environment variables (optionally loaded from a local
``.env`` file, which is git-ignored). Nothing secret is ever written to disk
by this package.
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
CACHE_DIR = PROJECT_ROOT / ".cache"

# OpenAI-compatible endpoints. Every provider below speaks the same
# Chat Completions protocol, so one client covers all of them.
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
        "key_env": "OLLAMA_API_KEY",  # Ollama ignores the key
        "default_model": "llama3.1:8b",
        "models": ["llama3.1:8b", "qwen2.5:7b"],
    },
}


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    temperature: float = 0.0
    max_tokens: int = 1024
    # Retrieval
    top_k: int = 5
    retriever: str = "bm25"  # bm25 | tfidf | dense | hybrid
    # Agent
    max_steps: int = 4
    max_pool: int = 10
    use_wikipedia: bool = False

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
