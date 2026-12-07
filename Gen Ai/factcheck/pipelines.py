"""Fact-checking pipelines.

1. ``LLMOnlyChecker``   – closed-book baseline: the LLM answers from its own knowledge.
2. ``SingleRAGChecker`` – one retrieval with the claim as query, then one verdict call.
3. ``EvidenceAgent``    – the proposed method: plan → iterative search → grounded verdict.

All three return a ``CheckResult`` so they can be compared directly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import prompts
from .data import Passage
from .llm import Usage

VALID = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
_ALIASES = {
    "SUPPORT": "SUPPORTS", "SUPPORTED": "SUPPORTS", "TRUE": "SUPPORTS",
    "REFUTE": "REFUTES", "REFUTED": "REFUTES", "FALSE": "REFUTES",
    "NEI": "NOT_ENOUGH_INFO", "NOT ENOUGH INFO": "NOT_ENOUGH_INFO", "NOT_ENOUGH_INFORMATION": "NOT_ENOUGH_INFO",
    "UNVERIFIABLE": "NOT_ENOUGH_INFO", "INSUFFICIENT": "NOT_ENOUGH_INFO",
}


def normalise_label(raw) -> str:
    lab = str(raw or "").strip().upper().replace("-", "_")
    lab = _ALIASES.get(lab, _ALIASES.get(lab.replace("_", " "), lab))
    return lab if lab in VALID else "NOT_ENOUGH_INFO"


def _conf(raw) -> float:
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return 0.5


def _ids(raw) -> list[int]:
    out = []
    for x in raw or []:
        try:
            out.append(int(str(x).strip("[]# ")))
        except ValueError:
            continue
    return out


def format_evidence(passages: list[Passage]) -> str:
    if not passages:
        return "(no evidence found)"
    return "\n".join(f"[{i}] {p.display()}" for i, p in enumerate(passages, 1))


@dataclass
class CheckResult:
    claim: str
    label: str
    confidence: float = 0.5
    rationale: str = ""
    cited: list[Passage] = field(default_factory=list)
    pool: list[Passage] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency: float = 0.0
    method: str = ""
    downgraded: bool = False  # True if the grounding guard changed the verdict

    def to_dict(self) -> dict:
        return {
            "claim": self.claim, "method": self.method, "label": self.label,
            "confidence": self.confidence, "rationale": self.rationale,
            "cited": [p.pid for p in self.cited], "pool": [p.pid for p in self.pool],
            "trace": self.trace, "downgraded": self.downgraded, "latency": round(self.latency, 3),
            "llm_calls": self.usage.calls, "cache_hits": self.usage.cache_hits,
            "prompt_tokens": self.usage.prompt_tokens, "completion_tokens": self.usage.completion_tokens,
        }


def _messages(user: str) -> list[dict]:
    return [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- baselines
class LLMOnlyChecker:
    name = "llm_only"

    def __init__(self, llm):
        self.llm = llm

    def check(self, claim: str) -> CheckResult:
        t0 = time.perf_counter()
        out, usage = self.llm.chat_json(_messages(
            prompts.LLM_ONLY.format(claim=claim, labels=prompts.LABEL_GUIDE)))
        return CheckResult(claim=claim, label=normalise_label(out.get("label")),
                           confidence=_conf(out.get("confidence")), rationale=str(out.get("rationale", "")),
                           usage=usage, latency=time.perf_counter() - t0, method=self.name,
                           trace=[{"step": "verdict", "output": out}])


class SingleRAGChecker:
    name = "single_rag"

    def __init__(self, llm, retriever, top_k: int = 5, grounding_guard: bool = True):
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.guard = grounding_guard

    def check(self, claim: str) -> CheckResult:
        t0 = time.perf_counter()
        hits = [p for p, _ in self.retriever.search(claim, self.top_k)]
        out, usage = self.llm.chat_json(_messages(prompts.SINGLE_RAG.format(
            claim=claim, evidence=format_evidence(hits), labels=prompts.LABEL_GUIDE)))
        label = normalise_label(out.get("label"))
        cited = [hits[i - 1] for i in _ids(out.get("evidence_ids")) if 1 <= i <= len(hits)]
        downgraded = False
        if self.guard and label != "NOT_ENOUGH_INFO" and not cited:
            label, downgraded = "NOT_ENOUGH_INFO", True
        return CheckResult(claim=claim, label=label, confidence=_conf(out.get("confidence")),
                           rationale=str(out.get("rationale", "")), cited=cited, pool=hits, usage=usage,
                           latency=time.perf_counter() - t0, method=self.name, downgraded=downgraded,
                           trace=[{"step": "retrieve", "query": claim, "hits": [p.pid for p in hits]},
                                  {"step": "verdict", "output": out}])


# --------------------------------------------------------------------------- agent
class EvidenceAgent:
    """Plan → search → (search again | verdict) loop with an evidence-grounding guard.

    * Planning: the LLM decomposes the claim into sub-questions and keyword queries.
    * Retrieval: the claim and every query are searched; results are merged into an
      evidence pool with reciprocal-rank fusion and capped at ``max_pool`` passages.
    * Reasoning: at each step the LLM sees the pool and either issues a new query for a
      missing sub-question or returns a verdict citing pool items.
    * Grounding guard: a SUPPORTS/REFUTES verdict that cites no valid evidence is
      downgraded to NOT_ENOUGH_INFO, so the agent cannot assert facts it did not retrieve.
    """

    name = "agent"

    def __init__(self, llm, retriever, top_k: int = 5, max_steps: int = 4, max_pool: int = 10,
                 max_queries: int = 3, grounding_guard: bool = True, planning: bool = True,
                 extra_tools: list | None = None):
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.max_steps = max_steps
        self.max_pool = max_pool
        self.max_queries = max_queries
        self.guard = grounding_guard
        self.planning = planning
        self.extra_tools = extra_tools or []  # e.g. live Wikipedia search

    # pool helpers
    def _search_into(self, query: str, pool: dict[str, list]) -> list[str]:
        found = []
        sources = [self.retriever] + self.extra_tools
        for src in sources:
            for rank, (p, _) in enumerate(src.search(query, self.top_k)):
                entry = pool.setdefault(p.pid, [p, 0.0])
                entry[1] += 1.0 / (60 + rank + 1)
                found.append(p.pid)
        return found

    def _ranked(self, pool: dict[str, list]) -> list[Passage]:
        ranked = sorted(pool.values(), key=lambda e: -e[1])[: self.max_pool]
        return [p for p, _ in ranked]

    def check(self, claim: str) -> CheckResult:
        t0 = time.perf_counter()
        usage = Usage()
        trace: list[dict] = []
        pool: dict[str, list] = {}

        sub_questions: list[str] = []
        queries: list[str] = [claim]
        if self.planning:
            plan, u = self.llm.chat_json(_messages(prompts.PLAN.format(claim=claim, n=self.max_queries)))
            usage.add(u)
            sub_questions = [str(q) for q in plan.get("sub_questions", [])][:5]
            queries += [str(q) for q in plan.get("queries", []) if str(q).strip()][: self.max_queries]
            trace.append({"step": "plan", "sub_questions": sub_questions, "queries": queries[1:]})

        history: list[str] = []
        for q in queries:
            hits = self._search_into(q, pool)
            history.append(q)
            trace.append({"step": "search", "query": q, "hits": hits})

        result_out: dict = {}
        evidence: list[Passage] = self._ranked(pool)
        for step in range(1, self.max_steps + 1):
            evidence = self._ranked(pool)
            last = step == self.max_steps
            msg = prompts.AGENT_STEP.format(
                claim=claim,
                sub_questions="\n".join(f"- {q}" for q in sub_questions) or "- (decide yourself)",
                history="; ".join(f'"{h}"' for h in history),
                evidence=format_evidence(evidence), labels=prompts.LABEL_GUIDE,
                force=prompts.FORCE_VERDICT if last else "")
            out, u = self.llm.chat_json(_messages(msg))
            usage.add(u)
            action = str(out.get("action", "verdict")).lower()
            query = str(out.get("query", "")).strip()
            if action == "search" and not last and query and query.lower() not in (h.lower() for h in history):
                hits = self._search_into(query, pool)
                history.append(query)
                trace.append({"step": "search", "query": query, "reason": out.get("reason", ""), "hits": hits})
                continue
            result_out = out
            break

        label = normalise_label(result_out.get("label"))
        cited = [evidence[i - 1] for i in _ids(result_out.get("evidence_ids")) if 1 <= i <= len(evidence)]
        downgraded = False
        if self.guard and label != "NOT_ENOUGH_INFO" and not cited:
            label, downgraded = "NOT_ENOUGH_INFO", True
        trace.append({"step": "verdict", "output": result_out, "downgraded": downgraded})
        return CheckResult(claim=claim, label=label, confidence=_conf(result_out.get("confidence")),
                           rationale=str(result_out.get("rationale", "")), cited=cited, pool=evidence,
                           trace=trace, usage=usage, latency=time.perf_counter() - t0, method=self.name,
                           downgraded=downgraded)


def build_checker(method: str, llm, retriever=None, **kw):
    if method == "llm_only":
        return LLMOnlyChecker(llm)
    if method == "single_rag":
        return SingleRAGChecker(llm, retriever, top_k=kw.get("top_k", 5))
    if method == "agent":
        return EvidenceAgent(llm, retriever, **kw)
    if method == "agent_no_plan":
        a = EvidenceAgent(llm, retriever, planning=False, **kw)
        a.name = "agent_no_plan"
        return a
    raise ValueError(f"Unknown method '{method}'")
