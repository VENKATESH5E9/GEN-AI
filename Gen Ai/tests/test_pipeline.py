"""Unit tests. They use a scripted LLM, so they run offline without an API key."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factcheck.data import Passage, stratified_sample, Claim
from factcheck.llm import ScriptedLLM, parse_json
from factcheck.metrics import citation_precision, classification_report, evidence_recall
from factcheck.pipelines import EvidenceAgent, LLMOnlyChecker, SingleRAGChecker, normalise_label
from factcheck.retrieval import BM25Retriever, HybridRetriever, TfidfRetriever

CORPUS = [
    Passage("Polar bear:1", "Polar bear", "The polar bear is classified as a vulnerable species because of sea ice loss."),
    Passage("Sea ice:3", "Sea ice", "Arctic sea ice extent has declined sharply since satellite records began in 1979."),
    Passage("Volcano:7", "Volcano", "Volcanoes emit roughly 0.3 to 0.4 gigatonnes of carbon dioxide per year."),
    Passage("Fossil fuel:2", "Fossil fuel", "Human fossil fuel burning emits about 35 gigatonnes of carbon dioxide per year."),
    Passage("Coral:5", "Coral reef", "Coral bleaching is caused by rising ocean temperatures."),
]


def test_bm25_finds_topical_passage():
    r = BM25Retriever(CORPUS)
    top = r.search("volcanoes carbon dioxide emissions", 2)
    assert top[0][0].pid == "Volcano:7"


def test_tfidf_and_hybrid():
    hy = HybridRetriever([BM25Retriever(CORPUS), TfidfRetriever(CORPUS)])
    pids = [p.pid for p, _ in hy.search("arctic sea ice decline", 3)]
    assert "Sea ice:3" in pids


def test_parse_json_variants():
    assert parse_json('```json\n{"label": "REFUTES"}\n```')["label"] == "REFUTES"
    assert parse_json('Sure! {"a": {"b": 1}} done')["a"]["b"] == 1
    assert parse_json('<think>hmm {x}</think>{"ok": true}')["ok"] is True


def test_label_normalisation():
    assert normalise_label("Supported") == "SUPPORTS"
    assert normalise_label("false") == "REFUTES"
    assert normalise_label("not enough info") == "NOT_ENOUGH_INFO"
    assert normalise_label("banana") == "NOT_ENOUGH_INFO"


def test_llm_only():
    llm = ScriptedLLM([{"label": "REFUTES", "confidence": 0.9, "rationale": "x"}])
    res = LLMOnlyChecker(llm).check("Volcanoes emit more CO2 than humans")
    assert res.label == "REFUTES" and res.cited == []


def test_single_rag_guard_downgrades_uncited_verdict():
    llm = ScriptedLLM([{"label": "SUPPORTS", "confidence": 0.8, "evidence_ids": []}])
    res = SingleRAGChecker(llm, BM25Retriever(CORPUS), top_k=3).check("polar bears are vulnerable")
    assert res.label == "NOT_ENOUGH_INFO" and res.downgraded


def test_agent_plans_searches_and_cites():
    llm = ScriptedLLM([
        {"sub_questions": ["How much CO2 do volcanoes emit?", "How much CO2 do humans emit?"],
         "queries": ["volcano carbon dioxide gigatonnes", "fossil fuel emissions"]},
        {"action": "search", "query": "human carbon dioxide per year", "reason": "need human total"},
        {"action": "verdict", "label": "REFUTES", "confidence": 0.95, "evidence_ids": [1, 2],
         "rationale": "Humans emit ~100x more."},
    ])
    agent = EvidenceAgent(llm, BM25Retriever(CORPUS), top_k=2, max_steps=4)
    res = agent.check("Volcanoes emit more carbon dioxide than humans do")
    assert res.label == "REFUTES"
    assert {p.pid for p in res.cited} <= {p.pid for p in res.pool}
    assert {"Volcano:7", "Fossil fuel:2"} <= {p.pid for p in res.pool}
    steps = [t["step"] for t in res.trace]
    assert steps[0] == "plan" and steps[-1] == "verdict" and steps.count("search") == 4
    assert res.usage.calls == 3


def test_agent_forces_verdict_on_last_step():
    llm = ScriptedLLM([{"sub_questions": [], "queries": []}] +
                      [{"action": "search", "query": f"q{i}"} for i in range(10)])
    res = EvidenceAgent(llm, BM25Retriever(CORPUS), max_steps=2).check("coral bleaching")
    # plan + 2 steps; the last step is forced to a verdict and the reply had no label -> NEI
    assert res.usage.calls == 3 and res.label == "NOT_ENOUGH_INFO"


def test_metrics():
    rep = classification_report(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "SUPPORTS"],
                                ["SUPPORTS", "SUPPORTS", "NOT_ENOUGH_INFO", "SUPPORTS"])
    assert rep["accuracy"] == 0.75
    assert abs(rep["per_class"]["SUPPORTS"]["f1"] - 0.8) < 1e-9
    assert evidence_recall([["a", "b"], []], [["a", "x"], ["y"]]) == 0.5
    assert citation_precision([["a"]], [["a", "z"]]) == 0.5


def test_stratified_sample_balanced_and_deterministic():
    claims = [Claim(str(i), f"c{i}", lab) for i, lab in
              enumerate(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"] * 10)]
    a = stratified_sample(claims, 4, seed=1)
    b = stratified_sample(claims, 4, seed=1)
    assert [c.cid for c in a] == [c.cid for c in b] and len(a) == 12
