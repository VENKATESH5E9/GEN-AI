"""Fact-checking pipelines.

* ``ClosedBookChecker``  – the LLM answers from its own knowledge (no tools, no retrieval).
* ``SingleRAGChecker``   – one search with the claim as query, then one verdict call.
* ``AgentChecker``       – LangChain tool-calling agent (``create_agent``) with corpus, Wikipedia,
  arXiv and web-search tools. Optional *claim decomposition* first splits the claim into
  atomic sub-claims that the agent verifies one by one.

Every pipeline returns a ``CheckResult``. Retrieval-based pipelines apply a grounding guard:
a SUPPORTS/REFUTES verdict that cites no retrieved evidence becomes NOT_ENOUGH_INFO.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .tools import Evidence, EvidenceRegistry, make_tools, parse_eids, snippet

LabelT = Literal["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]

LABEL_GUIDE = (
    "Labels: SUPPORTS = the evidence clearly confirms the claim; REFUTES = the evidence clearly "
    "contradicts it; NOT_ENOUGH_INFO = no evidence found, evidence is only loosely related, or it is "
    "insufficient to decide.")


class Verdict(BaseModel):
    """Final fact-checking verdict."""
    label: LabelT = Field(description="SUPPORTS, REFUTES or NOT_ENOUGH_INFO")
    confidence: float = Field(description="confidence between 0 and 1", ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list,
                                    description="ids like E1, E3 of the evidence the verdict relies on")
    rationale: str = Field(description="two or three sentences explaining the verdict")


class SubClaims(BaseModel):
    """Atomic sub-claims of a claim."""
    sub_claims: list[str] = Field(description="2-4 short, self-contained factual sub-claims, in English")


@dataclass
class CheckResult:
    claim: str
    method: str
    label: str = "NOT_ENOUGH_INFO"
    confidence: float = 0.0
    rationale: str = ""
    cited: list[Evidence] = field(default_factory=list)
    registry: EvidenceRegistry = field(default_factory=EvidenceRegistry)
    sub_claims: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    model_calls: int = 0
    tokens: int = 0
    latency: float = 0.0
    downgraded: bool = False
    hit_call_limit: bool = False
    final_call: bool = False

    def to_dict(self) -> dict:
        return {
            "claim": self.claim, "method": self.method, "label": self.label, "confidence": self.confidence,
            "rationale": self.rationale, "cited": [e.ref for e in self.cited],
            "retrieved": self.registry.refs(), "sub_claims": self.sub_claims, "trace": self.trace,
            "tool_calls": len(self.registry.calls),
            "tool_errors": sum("error" in c for c in self.registry.calls),
            "model_calls": self.model_calls, "tokens": self.tokens,
            "latency": round(self.latency, 2), "downgraded": self.downgraded, "hit_call_limit": self.hit_call_limit,
            "final_call": self.final_call,
        }


def _usage_handler():
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    return UsageMetadataCallbackHandler()


def _tokens(handler) -> int:
    return sum(v.get("total_tokens", 0) for v in (handler.usage_metadata or {}).values())


def _structured(model, schema):
    return model.with_structured_output(schema, method="function_calling")


def _finish(res: CheckResult, v: Verdict | dict | None, guard: bool) -> CheckResult:
    if v is None:
        return res
    if isinstance(v, dict):
        v = Verdict(**v)
    res.label, res.confidence, res.rationale = v.label, float(v.confidence), v.rationale
    res.cited = [e for e in (res.registry.get(i) for i in parse_eids(v.evidence_ids)) if e]
    if guard and res.label != "NOT_ENOUGH_INFO" and not res.cited:
        res.label, res.downgraded = "NOT_ENOUGH_INFO", True
    return res


MULTILINGUAL_NOTE = ("The claim may be written in Telugu or Hindi. If so, first translate it into English "
                     "and use English search queries. Always write the rationale in English.")


# --------------------------------------------------------------------------- closed book
class ClosedBookChecker:
    name = "closed_book"

    def __init__(self, model):
        self.model = model

    def check(self, claim: str) -> CheckResult:
        t0, h = time.perf_counter(), _usage_handler()
        msgs = [("system", "You are a careful fact-checker for scientific and technical claims. Answer from "
                           "your own knowledge only. " + LABEL_GUIDE + " " + MULTILINGUAL_NOTE),
                ("user", f'Claim: "{claim}"\nGive your verdict.')]
        v = _structured(self.model, Verdict).invoke(msgs, config={"callbacks": [h]})
        res = CheckResult(claim=claim, method=self.name, model_calls=1)
        _finish(res, v, guard=False)
        res.cited = []
        res.tokens, res.latency = _tokens(h), time.perf_counter() - t0
        res.trace = [{"step": "verdict", "label": res.label}]
        return res


# --------------------------------------------------------------------------- single-shot RAG
class SingleRAGChecker:
    name = "single_rag"

    def __init__(self, model, tool_name: str, settings, corpus_retriever=None, backends=None):
        self.model, self.tool_name, self.s = model, tool_name, settings
        self.retriever, self.backends = corpus_retriever, backends

    def check(self, claim: str) -> CheckResult:
        t0, h = time.perf_counter(), _usage_handler()
        reg = EvidenceRegistry()
        src = "corpus" if self.tool_name == "search_scientific_corpus" else self.tool_name.replace("search_", "")
        tools = {t.name: t for t in make_tools(reg, corpus_retriever=self.retriever, enabled=(src,),
                                               results_per_tool=5, snippet_chars=self.s.snippet_chars,
                                               backends=self.backends)}
        evidence = tools[self.tool_name].invoke({"query": claim})
        msgs = [("system", "You are a careful fact-checker. Decide using only the evidence given. " + LABEL_GUIDE
                 + " Cite the evidence ids you rely on. " + MULTILINGUAL_NOTE),
                ("user", f'Claim: "{claim}"\n\nEvidence:\n{evidence}')]
        v = _structured(self.model, Verdict).invoke(msgs, config={"callbacks": [h]})
        res = CheckResult(claim=claim, method=self.name, registry=reg, model_calls=1)
        _finish(res, v, guard=True)
        res.tokens, res.latency = _tokens(h), time.perf_counter() - t0
        res.trace = [{"step": "tool", "tool": self.tool_name, "query": claim, "results": reg.calls[0]["results"]},
                     {"step": "verdict", "label": res.label}]
        return res


# --------------------------------------------------------------------------- LangChain agent
AGENT_SYSTEM = """You are an evidence-retrieving fact-checking agent for scientific and technical claims.

Use the search tools to collect evidence before deciding:
- search_scientific_corpus: biomedical / life-science research abstracts
- search_arxiv: computer science, AI, physics, maths and engineering papers
- search_wikipedia: entities, history, general encyclopedic facts
- web_search: anything else, recent facts, technical documentation
Write short keyword queries (not the full claim). If a search returns nothing useful, rephrase or try
another tool. Make at most {max_searches} searches in total.

{labels}
Every SUPPORTS or REFUTES verdict must cite the evidence ids (E1, E2, ...) shown in the tool results.
{multilingual}
When you have enough evidence, or after {max_searches} searches, give the final verdict."""


class AgentChecker:
    """LangChain ``create_agent`` with search tools and structured (cited) verdicts."""

    def __init__(self, model, settings, *, enabled_tools=("corpus", "wikipedia", "arxiv", "web"),
                 corpus_retriever=None, decompose: bool = False, backends=None):
        self.model, self.s = model, settings
        self.enabled, self.retriever = enabled_tools, corpus_retriever
        self.decompose, self.backends = decompose, backends
        self.name = "agent_decomp" if decompose else "agent"

    def _decompose(self, claim: str, h) -> list[str]:
        msgs = [("system", "Split the claim into 2-4 atomic, self-contained factual sub-claims that together "
                           "are equivalent to the claim. Write them in English (translate if needed). "
                           "If the claim is already atomic, return it (in English) as the only sub-claim."),
                ("user", claim)]
        out = _structured(self.model, SubClaims).invoke(msgs, config={"callbacks": [h]})
        return [s for s in (out.sub_claims if out else []) if s.strip()][:4]

    def check(self, claim: str) -> CheckResult:
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelCallLimitMiddleware
        from langchain.agents.structured_output import ToolStrategy

        t0, h = time.perf_counter(), _usage_handler()
        reg = EvidenceRegistry()
        res = CheckResult(claim=claim, method=self.name, registry=reg)
        trace: list[dict] = []
        calls, decomposition_calls = 0, 0

        if self.decompose:
            res.sub_claims = self._decompose(claim, h)
            decomposition_calls = 1
            trace.append({"step": "decompose", "sub_claims": res.sub_claims})

        tools = make_tools(reg, corpus_retriever=self.retriever, enabled=self.enabled,
                           results_per_tool=self.s.results_per_tool, snippet_chars=self.s.snippet_chars,
                           backends=self.backends)
        max_searches = max(1, self.s.max_model_calls - 1)
        system = AGENT_SYSTEM.format(max_searches=max_searches, labels=LABEL_GUIDE, multilingual=MULTILINGUAL_NOTE)
        agent = create_agent(model=self.model, tools=tools, system_prompt=system,
                             response_format=ToolStrategy(Verdict),
                             middleware=[ModelCallLimitMiddleware(run_limit=self.s.max_model_calls,
                                                                  exit_behavior="end")])
        user = f'Claim: "{claim}"'
        if res.sub_claims:
            user += "\n\nVerify each sub-claim, then decide on the whole claim:\n" + "\n".join(
                f"{i}. {s}" for i, s in enumerate(res.sub_claims, 1))
        out = agent.invoke({"messages": [{"role": "user", "content": user}]},
                           config={"callbacks": [h], "recursion_limit": 4 * self.s.max_model_calls + 4})

        for m in out.get("messages", []):
            if getattr(m, "type", "") == "ai":
                calls += bool(m.response_metadata)  # the limit middleware's own notice is not an LLM call
                for tc in getattr(m, "tool_calls", None) or []:
                    if tc["name"] != "Verdict":
                        trace.append({"step": "tool", "tool": tc["name"], "query": tc["args"].get("query", "")})
        # attach the evidence ids each search returned (in call order)
        tool_steps = [t for t in trace if t["step"] == "tool"]
        for t, c in zip(tool_steps, reg.calls):
            t["results"] = c["results"]

        verdict = out.get("structured_response")
        if verdict is None:  # call limit reached, or the model answered in plain text: one final structured
            # call decides from the evidence collected so far
            res.final_call = True
            res.hit_call_limit = calls >= self.s.max_model_calls
            ev = "\n".join(f"[{e.eid}] ({e.source}) {e.title}: {snippet(e, self.s.snippet_chars)}" for e in reg.items)
            msgs = [("system", "Give the final fact-checking verdict using only this evidence. " + LABEL_GUIDE
                     + " Cite evidence ids."), ("user", f'Claim: "{claim}"\n\nEvidence:\n{ev or "(none)"}')]
            verdict = _structured(self.model, Verdict).invoke(msgs, config={"callbacks": [h]})
            calls += 1
        _finish(res, verdict, guard=True)
        trace.append({"step": "verdict", "label": res.label, "downgraded": res.downgraded})
        res.trace, res.model_calls = trace, calls + decomposition_calls
        res.tokens, res.latency = _tokens(h), time.perf_counter() - t0
        return res


METHODS = {
    "closed_book": "Closed-book LLM",
    "single_rag": "Single-shot RAG",
    "agent": "Tool-augmented agent",
    "agent_decomp": "Agent + claim decomposition",
}


def build_checker(method: str, model, settings, dataset: str = "scifact", corpus_retriever=None,
                  enabled_tools=None, backends=None):
    from .tools import tools_for_dataset

    enabled = enabled_tools or tools_for_dataset(dataset)
    if method == "closed_book":
        return ClosedBookChecker(model)
    if method == "single_rag":
        tool = "search_scientific_corpus" if (dataset == "scifact" and corpus_retriever is not None) \
            else "search_wikipedia"
        return SingleRAGChecker(model, tool, settings, corpus_retriever, backends)
    if method in ("agent", "agent_decomp"):
        return AgentChecker(model, settings, enabled_tools=enabled, corpus_retriever=corpus_retriever,
                            decompose=method == "agent_decomp", backends=backends)
    raise ValueError(f"Unknown method '{method}'")
