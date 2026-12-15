"""Offline tests: a local mock of an OpenAI-compatible API drives the real LangChain code paths."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import mock_openai  # noqa: E402
from factcheck.config import Settings  # noqa: E402
from factcheck.datasets import Claim, Doc, normalise_wiki_title, stratified_sample  # noqa: E402
from factcheck.llm import build_chat_model, is_daily_limit  # noqa: E402
from factcheck.metrics import classification_report, recall_at_k  # noqa: E402
from factcheck.pipelines import build_checker  # noqa: E402
from factcheck.retrieval import BM25Retriever  # noqa: E402
from factcheck.tools import EvidenceRegistry, make_tools, parse_eids  # noqa: E402

DOCS = [
    Doc("sf:1", "Vitamin D and birth weight", "Maternal vitamin D deficiency is associated with lower birth weight."),
    Doc("sf:2", "ALDH1 in breast cancer", "ALDH1 expression predicts poor prognosis in breast cancer."),
    Doc("sf:3", "Brown fat", "Cold exposure induces browning of subcutaneous white adipose tissue."),
]
FAKE = {
    "wikipedia": lambda q, n: [{"title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris, France.",
                                "url": "https://en.wikipedia.org/wiki/Eiffel_Tower"}],
    "arxiv": lambda q, n: [{"id": "1706.03762v7", "title": "Attention Is All You Need", "year": 2017,
                            "text": "We propose the Transformer.", "url": "http://arxiv.org/abs/1706.03762v7"}],
    "web": lambda q, n: [{"title": "Example", "text": "A web page.", "url": "https://example.org/a"}],
}


@pytest.fixture(scope="module")
def model():
    srv, url = mock_openai.start()
    os.environ["LLM_BASE_URL"] = url
    s = Settings(provider="ollama", model="mock")
    yield build_chat_model(s), s
    srv.shutdown()
    os.environ.pop("LLM_BASE_URL", None)


def test_registry_dedup_and_ids():
    reg = EvidenceRegistry()
    a = reg.add("web", "web:x", "t", "x")
    b = reg.add("web", "web:x", "t", "x")
    c = reg.add("arxiv", "arxiv:1", "t", "y")
    assert a.eid == b.eid == "E1" and c.eid == "E2" and reg.refs("arxiv") == ["arxiv:1"]
    assert parse_eids(["E1", "[E2]", 3]) == ["E1", "E2", "E3"] and parse_eids("E1 and E4") == ["E1", "E4"]


def test_tools_register_evidence():
    reg = EvidenceRegistry()
    tools = {t.name: t for t in make_tools(reg, corpus_retriever=BM25Retriever(DOCS), backends=FAKE)}
    assert set(tools) == {"search_scientific_corpus", "search_wikipedia", "search_arxiv", "web_search"}
    out = tools["search_scientific_corpus"].invoke({"query": "vitamin D birth weight"})
    assert "[E1]" in out and reg.items[0].ref == "sf:1"
    tools["search_wikipedia"].invoke({"query": "Eiffel"})
    assert "wiki:eiffel tower" in reg.refs("wikipedia")


def test_closed_book(model):
    m, s = model
    res = build_checker("closed_book", m, s).check("Vitamin D deficiency lowers birth weight")
    assert res.label == "SUPPORTS" and res.cited == [] and res.model_calls == 1 and res.tokens == 120


def test_single_rag_cites_corpus(model):
    m, s = model
    res = build_checker("single_rag", m, s, "scifact", BM25Retriever(DOCS)).check("vitamin D birth weight")
    assert res.label == "SUPPORTS" and res.cited and res.cited[0].ref == "sf:1"


def test_guard_downgrades_uncited(model):
    m, s = model
    res = build_checker("single_rag", m, s, "scifact", BM25Retriever(DOCS)).check("NOCITE vitamin D")
    assert res.label == "NOT_ENOUGH_INFO" and res.downgraded


def test_agent_uses_tools_and_cites(model):
    m, s = model
    res = build_checker("agent", m, s, "scifact", BM25Retriever(DOCS), backends=FAKE).check("brown fat cold")
    tools_used = [t["tool"] for t in res.trace if t["step"] == "tool"]
    assert tools_used == ["search_scientific_corpus", "search_wikipedia"]
    assert res.label == "REFUTES" and [e.eid for e in res.cited] == ["E1"]
    assert res.model_calls == 3 and not res.hit_call_limit


def test_agent_with_decomposition(model):
    m, s = model
    res = build_checker("agent_decomp", m, s, "fever", backends=FAKE).check("The Eiffel Tower is in Berlin")
    assert res.sub_claims == ["sub-claim one", "sub-claim two"]
    assert res.trace[0]["step"] == "decompose" and res.model_calls == 4


def test_agent_call_limit_falls_back_to_final_verdict(model):
    m, _ = model
    s = Settings(provider="ollama", model="mock", max_model_calls=3)
    res = build_checker("agent", m, s, "fever", backends=FAKE).check("LOOP claim")
    assert res.hit_call_limit and res.label in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
    assert len([t for t in res.trace if t["step"] == "tool"]) == 3
    assert res.model_calls == 4  # three agent calls and the final verdict call


def test_metrics_and_recall():
    rep = classification_report(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "SUPPORTS"],
                                ["SUPPORTS", "SUPPORTS", "NOT_ENOUGH_INFO", "SUPPORTS"])
    assert rep["accuracy"] == 0.75 and abs(rep["per_class"]["SUPPORTS"]["f1"] - 0.8) < 1e-9
    assert recall_at_k([["a", "b"], []], [["x", "a", "b"], ["y"]], 2) == 0.5
    assert recall_at_k([["a", "b"]], [["x", "a", "b"]], 3) == 1.0


def test_wiki_title_normalisation_and_sampling():
    assert normalise_wiki_title("Colin_Kaepernick_-LRB-quarterback-RRB-") == "colin kaepernick (quarterback)"
    claims = [Claim(str(i), f"c{i}", lab, "x") for i, lab in
              enumerate(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"] * 10)]
    assert [c.cid for c in stratified_sample(claims, 4, 1)] == [c.cid for c in stratified_sample(claims, 4, 1)]


def test_daily_limit_detection():
    assert is_daily_limit(Exception("Error 429: Rate limit reached ... tokens per day (TPD)"))
    assert not is_daily_limit(Exception("Rate limit reached on tokens per minute (TPM)"))


def test_abstract_snippet_keeps_the_conclusion():
    from factcheck.tools import Evidence, snippet

    text = "Background sentence. " + "filler words " * 200 + "We conclude that X reduces Y."
    s = snippet(Evidence("E1", "corpus", "sf:1", "t", text), 400)
    assert s.startswith("Background") and s.endswith("We conclude that X reduces Y.") and len(s) <= 402


def test_failed_search_is_logged_not_hidden(model):
    m, s = model

    def broken(q, n):
        raise TimeoutError("offline")

    res = build_checker("single_rag", m, s, "fever", backends={"wikipedia": broken}).check("some claim")
    assert res.to_dict()["tool_errors"] == 1 and res.label == "NOT_ENOUGH_INFO"


def test_retry_and_error_scoring():
    from factcheck.llm import check_with_retry

    class Flaky:
        n = 0

        def check(self, claim):
            self.n += 1
            if self.n < 3:
                raise ValueError("malformed tool call")
            return "ok"

    assert check_with_retry(Flaky(), "c", wait=0) == ("ok", 2)
    # a crashed claim is wrong even when the gold label is NOT_ENOUGH_INFO
    assert classification_report(["NOT_ENOUGH_INFO"], ["ERROR"])["accuracy"] == 0


def test_mcnemar_and_bootstrap():
    from factcheck.metrics import bootstrap_ci, mcnemar_exact

    gold = ["SUPPORTS"] * 6
    assert mcnemar_exact(gold, gold, ["REFUTES"] * 6) == 2 / 64
    assert mcnemar_exact(gold, gold, gold) == 1.0
    lo, hi = bootstrap_ci(gold, ["SUPPORTS"] * 3 + ["REFUTES"] * 3)
    assert 0 <= lo < 0.5 < hi <= 1


def test_web_links_must_be_real_and_not_dataset_hosts():
    from factcheck.tools import allowed_url

    assert allowed_url("https://pubmed.ncbi.nlm.nih.gov/38816412/")
    assert not allowed_url("/go/v1/AXdtMrN3sUUo")               # opaque redirect
    assert not allowed_url("https://huggingface.co/datasets/allenai/scifact")
