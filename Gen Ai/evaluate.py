"""Evaluate the fact-checking pipelines on a balanced Climate-FEVER sample.

Examples
--------
    python evaluate.py                               # 15 claims per class, all three methods
    python evaluate.py --per-class 10 --methods agent
    python evaluate.py --model openai/gpt-oss-120b --tag 120b

Outputs (in results/):
    predictions_<tag>_<method>.jsonl   one line per claim
    summary_<tag>.json                 all metrics
    summary_<tag>.md                   the results table for the paper / README

LLM answers are cached in .cache/, so an interrupted run can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from factcheck.config import RESULTS_DIR, Settings
from factcheck.data import evaluation_claims, load, stratified_sample
from factcheck.llm import ChatLLM, DailyLimitError, LLMError
from factcheck.metrics import citation_precision, classification_report, evidence_hit_rate, evidence_recall
from factcheck.pipelines import build_checker
from factcheck.retrieval import build_retriever

METHOD_NAMES = {
    "llm_only": "LLM only (no retrieval)",
    "single_rag": "Single-shot RAG",
    "agent_no_plan": "Agent without planning",
    "agent": "Evidence-retrieving agent (ours)",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["llm_only", "single_rag", "agent"],
                    choices=list(METHOD_NAMES))
    ap.add_argument("--per-class", type=int, default=15,
                    help="claims per label (default 15 -> 45 claims, fits Groq's free daily quota)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "tfidf", "dense", "hybrid"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--max-pool", type=int, default=10)
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between claims (helps with rate limits)")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    kw = {}
    if args.provider:
        kw["provider"] = args.provider
    if args.model:
        kw["model"] = args.model
    settings = Settings(**kw)
    llm = ChatLLM(settings)
    try:
        _ = llm.client
    except LLMError as e:
        print(f"ERROR: {e}")
        return 1

    corpus, claims = load()
    sample = stratified_sample(evaluation_claims(claims), args.per_class, args.seed)
    print(f"Corpus: {len(corpus)} passages | evaluation sample: {len(sample)} claims | "
          f"model: {settings.provider}/{settings.model} | retriever: {args.retriever}")
    retriever = build_retriever(corpus, args.retriever)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"config": {**vars(args), "provider": settings.provider, "model": settings.model,
                          "corpus_size": len(corpus)}, "methods": {}}

    for method in args.methods:
        checker = build_checker(method, llm, retriever, top_k=args.top_k, **(
            {"max_steps": args.max_steps, "max_pool": args.max_pool} if method.startswith("agent") else {}))
        rows, errors = [], 0
        t_start = time.time()
        for i, c in enumerate(sample, 1):
            try:
                res = checker.check(c.text)
                row = res.to_dict()
            except DailyLimitError as e:
                print(f"\nSTOPPED at claim {i}/{len(sample)} of '{method}': {e}")
                return 2
            except LLMError as e:
                errors += 1
                row = {"claim": c.text, "method": method, "label": "NOT_ENOUGH_INFO", "error": str(e),
                       "cited": [], "pool": [], "latency": 0, "llm_calls": 0, "prompt_tokens": 0,
                       "completion_tokens": 0, "cache_hits": 0, "downgraded": False}
                if "401" in str(e) or "invalid_api_key" in str(e).lower():
                    print("ERROR: the API key was rejected. Check your .env file.")
                    return 1
            row.update({"cid": c.cid, "gold": c.label, "gold_evidence": c.gold_evidence})
            rows.append(row)
            mark = "OK " if row["label"] == c.label else "-- "
            print(f"[{method}] {i:3d}/{len(sample)} {mark} gold={c.label:<16} pred={row['label']:<16} "
                  f"calls={row['llm_calls']} {row['latency']:.1f}s")
            if args.sleep:
                time.sleep(args.sleep)

        with open(RESULTS_DIR / f"predictions_{args.tag}_{method}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        gold = [r["gold"] for r in rows]
        pred = [r["label"] for r in rows]
        rep = classification_report(gold, pred)
        fresh = [r for r in rows if r["llm_calls"] > 0]
        rep.update({
            "name": METHOD_NAMES[method],
            "evidence_recall": evidence_recall([r["gold_evidence"] for r in rows], [r["pool"] for r in rows])
            if method != "llm_only" else None,
            "evidence_hit_rate": evidence_hit_rate([r["gold_evidence"] for r in rows], [r["pool"] for r in rows])
            if method != "llm_only" else None,
            "citation_precision": citation_precision([r["gold_evidence"] for r in rows], [r["cited"] for r in rows])
            if method != "llm_only" else None,
            "avg_llm_calls": sum(r["llm_calls"] + r["cache_hits"] for r in rows) / len(rows),
            "avg_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / len(rows),
            "avg_latency_s": (sum(r["latency"] for r in fresh) / len(fresh)) if fresh else None,
            "downgraded": sum(bool(r.get("downgraded")) for r in rows),
            "errors": errors,
            "wall_time_s": time.time() - t_start,
        })
        summary["methods"][method] = rep
        print(f"==> {METHOD_NAMES[method]}: accuracy={rep['accuracy']:.3f} macro-F1={rep['macro_f1']:.3f}")

    with open(RESULTS_DIR / f"summary_{args.tag}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    md = to_markdown(summary)
    (RESULTS_DIR / f"summary_{args.tag}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


def _f(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.1f}"


def to_markdown(summary: dict) -> str:
    cfg = summary["config"]
    lines = [f"Model: `{cfg['provider']}/{cfg['model']}` · retriever: {cfg['retriever']} · "
             f"top-k: {cfg['top_k']} · claims: {cfg['per_class'] * 3}",
             "",
             "| Method | Accuracy | Macro-F1 | F1 SUP | F1 REF | F1 NEI | Evidence recall | Citation precision | LLM calls | Tokens | Latency (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in summary["methods"].items():
        pc = r["per_class"]
        lat = "–" if r["avg_latency_s"] is None else f"{r['avg_latency_s']:.2f}"
        lines.append(
            f"| {r['name']} | {_f(r['accuracy'])} | {_f(r['macro_f1'])} | {_f(pc['SUPPORTS']['f1'])} | "
            f"{_f(pc['REFUTES']['f1'])} | {_f(pc['NOT_ENOUGH_INFO']['f1'])} | {_f(r['evidence_recall'])} | "
            f"{_f(r['citation_precision'])} | {r['avg_llm_calls']:.1f} | {r['avg_tokens']:.0f} | {lat} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
