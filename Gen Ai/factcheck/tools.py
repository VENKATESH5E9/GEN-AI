"""LangChain tools used by the fact-checking agent, plus the evidence registry.

Tools
-----
* ``search_scientific_corpus`` – BM25 over the local SciFact corpus (5,183 abstracts)
* ``search_wikipedia``         – MediaWiki full-text search + page introductions
* ``search_arxiv``             – arXiv API (titles + abstracts of papers)
* ``web_search``               – web search through the ddgs package (no API key)

Every result a tool returns is registered under a short id (``E1``, ``E2``, …). The agent
must cite these ids in its verdict; the registry also records the retrieval order, which
is what evidence recall@k is computed from.

Web results from dataset-hosting sites (Hugging Face, GitHub, Kaggle, …) are dropped so the
agent cannot simply look up the benchmark's own answer key.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.tools import tool

from .datasets import normalise_wiki_title

BLOCKED_DOMAINS = ("huggingface.co", "github.com", "githubusercontent.com", "kaggle.com", "paperswithcode.com",
                   "fever.ai", "allenai.org", "scifact", "tensorflow.org/datasets")

WEB_ENGINES = ("yahoo", "duckduckgo", "brave", "mojeek")  # tried in this order; no API key needed

_HEADERS = {"User-Agent": "factcheck-agent/2.0 (student research project)"}


@dataclass
class Evidence:
    eid: str
    source: str     # corpus | wikipedia | arxiv | web
    ref: str        # sf:<doc>, wiki:<title>, arxiv:<id>, web:<url>
    title: str
    text: str
    url: str = ""
    query: str = ""


@dataclass
class EvidenceRegistry:
    items: list[Evidence] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)  # tool-call log: tool, query, returned eids

    def add(self, source: str, ref: str, title: str, text: str, url: str = "", query: str = "") -> Evidence:
        for e in self.items:
            if e.ref == ref:
                return e
        e = Evidence(eid=f"E{len(self.items) + 1}", source=source, ref=ref, title=title, text=text, url=url,
                     query=query)
        self.items.append(e)
        return e

    def get(self, eid: str) -> Evidence | None:
        eid = str(eid).strip().strip("[]").upper()
        if not eid.startswith("E"):
            eid = "E" + eid
        return next((e for e in self.items if e.eid == eid), None)

    def refs(self, source: str | None = None) -> list[str]:
        """Retrieved evidence ids in first-retrieval order (optionally one source only)."""
        return [e.ref for e in self.items if source is None or e.source == source]


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def _clip_abstract(text: str, n: int) -> str:
    """Shorten a research abstract to its opening and its end.

    Abstracts state their finding in the last sentences, so cutting only the tail would remove
    exactly the part that confirms or contradicts a claim.
    """
    text = " ".join(str(text).split())
    if len(text) <= n:
        return text
    head = n // 4
    tail = text[-(n - head):]
    return _clip(text, head) + " " + tail.split(" ", 1)[-1]


def snippet(e: Evidence, n: int) -> str:
    """Text of one evidence item as the LLM sees it."""
    return _clip_abstract(e.text, n) if e.source in ("corpus", "arxiv") else _clip(e.text, n)


def _fmt(items: list[Evidence], n: int) -> str:
    if not items:
        return "No results."
    return "\n".join(f"[{e.eid}] ({e.source}) {e.title}: {snippet(e, n)}" for e in items)


# ----------------------------------------------------------------------------- backends (network)
def wikipedia_backend(query: str, n: int) -> list[dict]:
    def get(params):
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=_HEADERS), timeout=20) as r:
                    return json.loads(r.read().decode())
            except OSError:  # timeouts, HTTP 429/5xx
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))

    hits = get({"action": "query", "list": "search", "srsearch": query, "srlimit": n})["query"]["search"]
    if not hits:
        return []
    titles = [h["title"] for h in hits]
    pages = get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "redirects": 1,
                 "titles": "|".join(titles)})["query"]["pages"]
    by_title = {p.get("title"): p.get("extract", "") for p in pages.values()}
    return [{"title": t, "text": by_title.get(t, ""), "url": "https://en.wikipedia.org/wiki/" + t.replace(" ", "_")}
            for t in titles]


def arxiv_backend(query: str, n: int) -> list[dict]:
    import arxiv

    client = arxiv.Client(page_size=n, delay_seconds=1.0, num_retries=2)
    out = []
    for r in client.results(arxiv.Search(query=query, max_results=n)):
        out.append({"id": r.get_short_id(), "title": r.title, "text": r.summary, "url": r.entry_id,
                    "year": r.published.year if r.published else ""})
    return out


def allowed_url(url: str) -> bool:
    """Keep only absolute links whose real site is visible and is not a dataset host.

    Some search engines return opaque redirect links ("/go/v1/..."). Those could hide a blocked
    site and cannot be checked by the reader, so they are rejected.
    """
    return url.startswith(("http://", "https://")) and not any(b in url.lower() for b in BLOCKED_DOMAINS)


def web_backend(query: str, n: int) -> list[dict]:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    error = None
    for engine in WEB_ENGINES:
        try:
            rows = DDGS().text(query, max_results=n + 4, backend=engine)
        except DDGSException as e:
            if "No results" not in str(e):
                error = e
            continue
        out = [{"title": r.get("title", ""), "text": r.get("body", ""), "url": r["href"]}
               for r in rows if allowed_url(r.get("href", ""))]
        if out:
            return out[:n]
    if error:
        raise error
    return []


# ----------------------------------------------------------------------------- tool factory
def make_tools(registry: EvidenceRegistry, *, corpus_retriever=None, enabled: tuple[str, ...] = (
        "corpus", "wikipedia", "arxiv", "web"), results_per_tool: int = 4, snippet_chars: int = 350,
        backends: dict[str, Callable] | None = None) -> list:
    """Build LangChain tools bound to `registry`. `backends` lets tests replace network calls."""
    b = {"wikipedia": wikipedia_backend, "arxiv": arxiv_backend, "web": web_backend, **(backends or {})}
    n, chars = results_per_tool, snippet_chars
    tools = []

    def logged(name, query, items):
        registry.calls.append({"tool": name, "query": query, "results": [e.eid for e in items]})
        return _fmt(items, chars)

    def failed(name, query, label, err):
        """Log a failed search so that evaluation can report it instead of hiding it."""
        registry.calls.append({"tool": name, "query": query, "results": [], "error": f"{type(err).__name__}: {err}"[:200]})
        return f"{label} search failed. Try another tool."

    if "corpus" in enabled and corpus_retriever is not None:
        @tool("search_scientific_corpus")
        def search_scientific_corpus(query: str) -> str:
            """Search a local corpus of peer-reviewed biomedical and life-science research abstracts.
            Use for medical, biological, clinical and health claims. Input: a short keyword query."""
            items = [registry.add("corpus", d.pid, d.title, d.text, query=query)
                     for d, _ in corpus_retriever.search(query, n)]
            return logged("search_scientific_corpus", query, items)

        tools.append(search_scientific_corpus)

    if "wikipedia" in enabled:
        @tool("search_wikipedia")
        def search_wikipedia(query: str) -> str:
            """Search English Wikipedia and return the introduction of the best-matching articles.
            Use for people, places, organisations, works, events and general encyclopedic facts.
            Input: a short query, ideally the name of the entity."""
            try:
                rows = b["wikipedia"](query, n)
            except Exception as e:
                return failed("search_wikipedia", query, "Wikipedia", e)
            items = [registry.add("wikipedia", "wiki:" + normalise_wiki_title(r["title"]), r["title"], r["text"],
                                  r.get("url", ""), query) for r in rows if r.get("text")]
            return logged("search_wikipedia", query, items)

        tools.append(search_wikipedia)

    if "arxiv" in enabled:
        @tool("search_arxiv")
        def search_arxiv(query: str) -> str:
            """Search arXiv for research papers (computer science, AI/ML, physics, mathematics,
            engineering, quantitative biology). Returns titles and abstracts. Input: keywords."""
            try:
                rows = b["arxiv"](query, n)
            except Exception as e:
                return failed("search_arxiv", query, "arXiv", e)
            items = [registry.add("arxiv", f"arxiv:{r['id']}", f"{r['title']} ({r.get('year', '')})", r["text"],
                                  r.get("url", ""), query) for r in rows]
            return logged("search_arxiv", query, items)

        tools.append(search_arxiv)

    if "web" in enabled:
        @tool("web_search")
        def web_search(query: str) -> str:
            """Search the web. Use for recent facts, technical documentation, news,
            or when the other tools return nothing useful. Input: a short query."""
            try:
                rows = b["web"](query, n)
            except Exception as e:
                return failed("web_search", query, "Web", e)
            items = [registry.add("web", "web:" + r["url"], r["title"], r["text"], r["url"], query) for r in rows]
            return logged("web_search", query, items)

        tools.append(web_search)

    return tools


def tools_for_dataset(dataset: str) -> tuple[str, ...]:
    """Default tool set per benchmark (all tools are always available in the app)."""
    return ("corpus", "wikipedia", "arxiv", "web") if dataset == "scifact" else ("wikipedia", "arxiv", "web")


_EID = re.compile(r"E\d+", re.I)


def parse_eids(raw) -> list[str]:
    if isinstance(raw, str):
        return [m.upper() for m in _EID.findall(raw)]
    out = []
    for x in raw or []:
        out += [m.upper() for m in _EID.findall(str(x))] or ([f"E{int(x)}"] if str(x).isdigit() else [])
    return out
