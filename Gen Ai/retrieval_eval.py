"""Retrieval-only evaluation (no LLM, no API key needed).

Measures how often each retriever finds the annotated gold evidence when the claim
text is used directly as the query, over every non-DISPUTED Climate-FEVER claim that
has at least one SUPPORTS/REFUTES evidence sentence.

    python retrieval_eval.py                 # bm25 and tfidf
    python retrieval_eval.py --retrievers bm25 tfidf dense hybrid

Writes results/retrieval_results.json and results/retrieval_results.md.
"""
from __future__ import annotations

import argparse
import json
import time

from factcheck.config import RESULTS_DIR
from factcheck.data import evaluation_claims, load
from factcheck.metrics import evidence_hit_rate, evidence_recall
from factcheck.retrieval import build_retriever

KS = (1, 3, 5, 10, 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "tfidf"])
    args = ap.parse_args()

    corpus, claims = load()
    claims = [c for c in evaluation_claims(claims) if c.gold_evidence]
    print(f"{len(corpus)} passages, {len(claims)} claims with gold evidence")
    out = {"corpus_size": len(corpus), "n_claims": len(claims), "k": list(KS), "retrievers": {}}
    for kind in args.retrievers:
        try:
            t0 = time.perf_counter()
            r = build_retriever(corpus, kind)
            build_s = time.perf_counter() - t0
        except ImportError as e:
            print(f"skip {kind}: {e}")
            continue
        t0 = time.perf_counter()
        hits = [[p.pid for p, _ in r.search(c.text, max(KS))] for c in claims]
        q_ms = 1000 * (time.perf_counter() - t0) / len(claims)
        gold = [c.gold_evidence for c in claims]
        res = {"build_s": build_s, "query_ms": q_ms,
               "recall": {k: evidence_recall(gold, [h[:k] for h in hits]) for k in KS},
               "hit_rate": {k: evidence_hit_rate(gold, [h[:k] for h in hits]) for k in KS}}
        out["retrievers"][r.name] = res
        print(kind, {k: round(v, 3) for k, v in res["recall"].items()}, f"{q_ms:.1f} ms/query")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval_results.json").write_text(json.dumps(out, indent=2))
    lines = ["| Retriever | " + " | ".join(f"Recall@{k}" for k in KS) + " | " +
             " | ".join(f"Hit@{k}" for k in KS) + " | ms/query |",
             "|---" * (2 * len(KS) + 2) + "|"]
    for name, r in out["retrievers"].items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * r['recall'][k]:.1f}" for k in KS) + " | " +
                     " | ".join(f"{100 * r['hit_rate'][k]:.1f}" for k in KS) + f" | {r['query_ms']:.1f} |")
    (RESULTS_DIR / "retrieval_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
