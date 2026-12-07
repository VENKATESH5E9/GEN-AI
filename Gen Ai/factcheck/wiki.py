"""Optional live Wikipedia search tool for the agent (used in the app, not in evaluation).

Uses the public MediaWiki API: full-text search, then the plain-text intro of each
hit, split into sentences. Results are returned as ``Passage`` objects so the agent
treats them exactly like corpus evidence.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from .data import Passage

API = "https://en.wikipedia.org/w/api.php"
_HEADERS = {"User-Agent": "FactCheckAgent/1.0 (student research project)"}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


class WikipediaTool:
    name = "wikipedia"

    def __init__(self, n_pages: int = 2, sentences_per_page: int = 4):
        self.n_pages = n_pages
        self.sentences_per_page = sentences_per_page

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        try:
            hits = _get({"action": "query", "list": "search", "srsearch": query,
                         "srlimit": self.n_pages})["query"]["search"]
            if not hits:
                return []
            titles = "|".join(h["title"] for h in hits)
            pages = _get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                          "titles": titles})["query"]["pages"]
        except Exception:
            return []  # network problems must never break a fact-check
        out: list[tuple[Passage, float]] = []
        for page in pages.values():
            title = page.get("title", "")
            sents = [s.strip() for s in _SENT.split(page.get("extract", "")) if len(s.strip()) > 30]
            for i, s in enumerate(sents[: self.sentences_per_page]):
                out.append((Passage(pid=f"wiki:{title}:{i}", title=f"Wikipedia (live): {title}", text=s), 1.0))
        return out[:k]
