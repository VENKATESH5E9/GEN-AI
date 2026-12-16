"""Evaluate the fact-checking pipelines on SciFact and FEVER (English, Telugu, Hindi).

Examples
--------
    python evaluate.py                                   # SciFact + FEVER, English, 4 methods, 5 claims/label
    python evaluate.py --dataset scifact --per-class 10
    python evaluate.py --langs en te hi                  # adds the multilingual experiment
    python evaluate.py --summary-only                    # recompute tables from saved predictions

Every prediction is appended to results/runs/<tag>/<dataset>_<lang>_<method>.jsonl as soon as it
is made, so an interrupted run (e.g. the provider's daily quota) continues where it stopped when
you run the same command again. Tables: results/summary_<tag>.md / .json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from factcheck.config import RESULTS_DIR, Settings
from factcheck.datasets import data_source, load, stratified_sample
from factcheck.llm import MissingKeyError, build_chat_model, check_with_retry, is_daily_limit
from factcheck.metrics import bootstrap_ci, classification_report, hit_at_k, mcnemar_exact, recall_at_k
from factcheck.multilingual import LANGS, translate_claims
from factcheck.pipelines import METHODS, build_checker
from factcheck.retrieval import BM25Retriever

KS = (1, 5, 10, None)
GOLD_PREFIX = {"scifact": "sf:", "fever": "wiki:"}


def run_dir(tag: str):
    return RESULTS_DIR / "runs" / tag


def done_ids(path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not row.get("error"):
                out.add(row["cid"])
    return out


def evaluate(args) -> int:
    kw = {"max_model_calls": args.max_calls, "snippet_chars": args.snippet_chars}
    if args.provider:
        kw["provider"] = args.provider
    if args.model:
        kw["model"] = args.model
    settings = Settings(**kw)
    try:
        model = build_chat_model(settings)
        translator = model
        if args.translator:  # e.g. groq/openai/gpt-oss-120b
            prov, name = args.translator.split("/", 1)
            translator = build_chat_model(Settings(provider=prov, model=name))
    except MissingKeyError as e:
        print(f"ERROR: {e}")
        return 1
    out_dir = run_dir(args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "provider": settings.provider,
                                                     "model": settings.model}, indent=2))
    datasets = ["scifact", "fever"] if args.dataset == "both" else [args.dataset]
    for ds in datasets:
        docs, claims = load(ds)
        sample = stratified_sample(claims, args.per_class, args.seed)
        retriever = BM25Retriever(docs) if docs else None
        print(f"\n=== {ds}: {len(sample)} claims (source: {data_source(ds)}) | model {settings.provider}/{settings.model}")
        for lang in args.langs:
            methods = args.methods if lang == "en" else [m for m in args.methods if m in args.ml_methods]
            try:
                texts = translate_claims(translator, sample, ds, lang)
            except Exception as e:
                if is_daily_limit(e):
                    print(f"\nSTOPPED (daily quota) while translating to {LANGS[lang]}. Run again tomorrow.")
                    return 2
                raise
            for method in methods:
                path = out_dir / f"{ds}_{lang}_{method}.jsonl"
                done = done_ids(path)
                todo = [c for c in sample if c.cid not in done]
                if not todo:
                    print(f"[{ds}/{lang}/{method}] already complete")
                    continue
                checker = build_checker(method, model, settings, ds, retriever)
                for i, c in enumerate(todo, 1):
                    claim_text = texts[c.cid]
                    try:
                        res, retries = check_with_retry(checker, claim_text)
                        row = {**res.to_dict(), "retries": retries}
                    except Exception as e:  # noqa: BLE001
                        if is_daily_limit(e):
                            print(f"\nSTOPPED: daily quota reached for {settings.model} "
                                  f"({ds}/{lang}/{method}, {len(done) + i - 1}/{len(sample)} done). "
                                  "Run the same command again tomorrow to continue.")
                            return 2
                        row = {"claim": claim_text, "method": method, "label": "ERROR",  # counted as wrong
                               "error": f"{type(e).__name__}: {e}"[:500], "retrieved": [], "cited": [],
                               "model_calls": 0, "tokens": 0, "latency": 0}
                    row.update({"cid": c.cid, "dataset": ds, "lang": lang, "gold": c.label, "gold_evidence": c.gold,
                                "claim_en": c.text})
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ok = "OK " if row["label"] == c.label else ("ERR" if row.get("error") else "-- ")
                    print(f"[{ds}/{lang}/{method}] {len(done) + i:3d}/{len(sample)} {ok} gold={c.label:<16} "
                          f"pred={row['label']:<16} tools={row.get('tool_calls', 0)} tokens={row['tokens']} "
                          f"{row['latency']:.1f}s")
                    if args.sleep:
                        time.sleep(args.sleep)
    return 0


def summarize(tag: str) -> dict:
    out_dir = run_dir(tag)
    cfg = json.loads((out_dir / "config.json").read_text()) if (out_dir / "config.json").exists() else {}
    table, preds = [], {}
    for path in sorted(out_dir.glob("*.jsonl")):
        ds, lang, method = path.stem.split("_", 2)
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # keep the last record per claim (a re-run after an error replaces it)
        rows = list({r["cid"]: r for r in rows}.values())
        rep = classification_report([r["gold"] for r in rows], [r["label"] for r in rows])
        pref = GOLD_PREFIX[ds]
        retrieved = [[x for x in r.get("retrieved", []) if x.startswith(pref)] for r in rows]
        gold = [r["gold_evidence"] for r in rows]
        rec = {("all" if k is None else str(k)): recall_at_k(gold, retrieved, k) for k in KS}
        hits = {("all" if k is None else str(k)): hit_at_k(gold, retrieved, k) for k in KS}
        ok = [r for r in rows if not r.get("error")]
        entry = {"dataset": ds, "lang": lang, "method": method, "name": METHODS.get(method, method), **rep,
                 "evidence_recall": rec if method != "closed_book" else None,
                 "evidence_hit": hits if method != "closed_book" else None,
                 "avg_model_calls": sum(r.get("model_calls", 0) for r in ok) / max(1, len(ok)),
                 "avg_tool_calls": sum(r.get("tool_calls", 0) for r in ok) / max(1, len(ok)),
                 "avg_tokens": sum(r.get("tokens", 0) for r in ok) / max(1, len(ok)),
                 # median: one claim that ran while the computer was asleep must not distort the figure
                 "median_latency_s": statistics.median([r.get("latency", 0) for r in ok] or [0]),
                 "downgraded": sum(bool(r.get("downgraded")) for r in rows),
                 "tool_errors": sum(r.get("tool_errors", 0) for r in ok), "retries": sum(r.get("retries", 0) for r in ok),
                 "hit_call_limit": sum(bool(r.get("hit_call_limit")) for r in rows),
                 "accuracy_ci95": bootstrap_ci([r["gold"] for r in rows], [r["label"] for r in rows]),
                 "errors": len(rows) - len(ok)}
        preds[ds, lang, method] = {r["cid"]: (r["gold"], r["label"]) for r in rows}
        table.append(entry)
    order = {m: i for i, m in enumerate(METHODS)}
    table.sort(key=lambda e: (e["dataset"], list(LANGS).index(e["lang"]), order.get(e["method"], 9)))
    # paired significance test of every retrieval method against the closed-book LLM
    for e in table:
        base, own = preds.get((e["dataset"], e["lang"], "closed_book")), preds[e["dataset"], e["lang"], e["method"]]
        ids = [c for c in own if base and c in base]
        e["p_vs_closed_book"] = mcnemar_exact([own[c][0] for c in ids], [own[c][1] for c in ids],
                                              [base[c][1] for c in ids]) if ids and e["method"] != "closed_book" else None
    summary = {"config": cfg, "results": table}
    (RESULTS_DIR / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    (RESULTS_DIR / f"summary_{tag}.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def _p(x):
    return "–" if x is None else f"{100 * x:.1f}"


def to_markdown(summary: dict) -> str:
    cfg = summary.get("config", {})
    lines = [f"Model: `{cfg.get('provider')}/{cfg.get('model')}` · claims per label: {cfg.get('per_class')} · "
             f"max LLM calls per claim: {cfg.get('max_calls')}", "",
             "| Dataset | Lang | Method | n | Accuracy (95% CI) | Macro-F1 | Recall@1 | Recall@5 | Recall@10 | "
             "LLM calls | Tool calls | Tokens | Median time (s) | Errors |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in summary["results"]:
        r = e["evidence_recall"] or {}
        lines.append(f"| {e['dataset']} | {e['lang']} | {e['name']} | {e['n']} | "
                     f"{_p(e['accuracy'])} ({_p(e['accuracy_ci95'][0])}–{_p(e['accuracy_ci95'][1])}) | "
                     f"{_p(e['macro_f1'])} | {_p(r.get('1'))} | {_p(r.get('5'))} | {_p(r.get('10'))} | "
                     f"{e['avg_model_calls']:.1f} | {e['avg_tool_calls']:.1f} | {e['avg_tokens']:.0f} | "
                     f"{e['median_latency_s']:.1f} | {e['errors']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="both", choices=["scifact", "fever", "both"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--langs", nargs="+", default=["en"], choices=list(LANGS))
    ap.add_argument("--ml-methods", nargs="+", default=["closed_book", "agent_decomp"], choices=list(METHODS),
                    help="methods run on Telugu/Hindi claims (default: closed_book agent_decomp)")
    ap.add_argument("--per-class", type=int, default=5, help="claims per label (default 5 -> 15 per dataset)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--translator", help="provider/model that translates claims to te/hi (default: same model)")
    ap.add_argument("--max-calls", type=int, default=6, help="max LLM calls per claim inside the agent")
    ap.add_argument("--snippet-chars", type=int, default=600, help="characters of each result shown to the LLM")
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between claims (rate limits)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    code = 0 if args.summary_only else evaluate(args)
    if code == 1:
        return 1
    if run_dir(args.tag).exists():
        s = summarize(args.tag)
        print("\n" + to_markdown(s))
        print(f"Saved results/summary_{args.tag}.md and .json")
    return code


if __name__ == "__main__":
    sys.exit(main())
