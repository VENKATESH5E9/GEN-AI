"""Offline retrieval study on SciFact (no LLM, no API key).

Uses each claim's text as the query against the 5,183-abstract corpus and measures how often
the gold abstracts are retrieved (evidence recall@k and hit@k). FEVER is not included here
because its evidence lives on live Wikipedia, which the agent queries at run time.

    python retrieval_eval.py
"""
from __future__ import annotations

import json
import time

from factcheck.config import RESULTS_DIR
from factcheck.datasets import load
from factcheck.metrics import hit_at_k, recall_at_k
from factcheck.retrieval import build_retriever

KS = (1, 3, 5, 10, 20, 50)


def main() -> None:
    docs, claims = load("scifact")
    claims = [c for c in claims if c.gold]
    print(f"SciFact: {len(docs)} abstracts, {len(claims)} dev claims with gold evidence")
    out = {"dataset": "scifact", "corpus_size": len(docs), "n_claims": len(claims), "k": list(KS), "retrievers": {}}
    for kind in ("bm25", "tfidf"):
        t0 = time.perf_counter()
        r = build_retriever(docs, kind)
        build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        hits = [[d.pid for d, _ in r.search(c.text, max(KS))] for c in claims]
        q_ms = 1000 * (time.perf_counter() - t0) / len(claims)
        gold = [c.gold for c in claims]
        out["retrievers"][kind] = {
            "build_s": build_s, "query_ms": q_ms,
            "recall": {k: recall_at_k(gold, hits, k) for k in KS},
            "hit_rate": {k: hit_at_k(gold, hits, k) for k in KS}}
        print(kind, {k: round(v, 3) for k, v in out["retrievers"][kind]["recall"].items()}, f"{q_ms:.1f} ms/query")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval_scifact.json").write_text(json.dumps(out, indent=2))
    head = "| Retriever | " + " | ".join(f"Recall@{k}" for k in KS) + " | ms/query |"
    lines = [head, "|---" * (len(KS) + 2) + "|"]
    for name, r in out["retrievers"].items():
        lines.append(f"| {name.upper()} | " + " | ".join(f"{100 * r['recall'][k]:.1f}" for k in KS)
                     + f" | {r['query_ms']:.1f} |")
    (RESULTS_DIR / "retrieval_scifact.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
