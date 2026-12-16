"""Offline SciFact analyses used in the paper (no LLM, no API key).

1. Retrieval ablation: BM25 with/without titles, TF-IDF, and their fusion; 95% bootstrap intervals.
2. Recall by label and by claim length.
3. Evidence visibility: how often the shortened abstract shown to the LLM still contains a gold rationale sentence.

    python analysis_scifact.py        # writes results/analysis_scifact.json
"""
from __future__ import annotations

import json
import random
import statistics as st

from factcheck.config import DATA_DIR, RESULTS_DIR
from factcheck.datasets import Doc, load
from factcheck.metrics import recall_at_k
from factcheck.retrieval import BM25Retriever, HybridRetriever, TfidfRetriever, tokenize
from factcheck.tools import _clip, _clip_abstract

KS = (1, 3, 5, 10, 20, 50)


def ci(vals, n=2000, seed=0):
    rng = random.Random(seed)
    m = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def norm(s):
    return " ".join(s.split())


def main() -> None:
    docs, claims = load("scifact")
    gold = [c for c in claims if c.gold]
    out: dict = {"n_claims": len(gold), "n_docs": len(docs)}

    bm, tf = BM25Retriever(docs), TfidfRetriever(docs)
    no_title = BM25Retriever([Doc(d.pid, "", d.text) for d in docs])
    title_only = BM25Retriever([Doc(d.pid, d.title, "") for d in docs])
    systems = {"BM25, title only": title_only, "BM25, abstract only": no_title, "TF-IDF": tf, "BM25": bm,
               "BM25 + TF-IDF (RRF)": HybridRetriever([bm, tf])}
    runs = {}
    out["ablation"] = {}
    for name, r in systems.items():
        runs[name] = [[d.pid for d, _ in r.search(c.text, 50)] for c in gold]
        row = {k: recall_at_k([c.gold for c in gold], runs[name], k) for k in KS}
        per = [recall_at_k([c.gold], [h], 5) for c, h in zip(gold, runs[name])]
        out["ablation"][name] = {"recall": row, "r5_ci": ci(per)}
        print(f"{name:24}", {k: round(100 * v, 1) for k, v in row.items()}, [round(100 * x, 1) for x in ci(per)])

    out["by_group"] = {}
    med = st.median(len(tokenize(c.text)) for c in gold)
    groups = {"SUPPORTS": lambda c: c.label == "SUPPORTS", "REFUTES": lambda c: c.label == "REFUTES",
              f"short (<= {med:.0f} terms)": lambda c: len(tokenize(c.text)) <= med,
              f"long (> {med:.0f} terms)": lambda c: len(tokenize(c.text)) > med,
              "one gold abstract": lambda c: len(c.gold) == 1, "several gold abstracts": lambda c: len(c.gold) > 1}
    for g, f in groups.items():
        sel = [i for i, c in enumerate(gold) if f(c)]
        row = {k: recall_at_k([gold[i].gold for i in sel], [runs["BM25"][i] for i in sel], k) for k in (1, 5, 10)}
        out["by_group"][g] = {"n": len(sel), **row}
        print(f"{g:24}", len(sel), {k: round(100 * v, 1) for k, v in row.items()})

    # ---- evidence visibility
    raw = {}
    with open(DATA_DIR / "scifact" / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            raw[str(d["doc_id"])] = d["abstract"]
    lens = [len(norm(" ".join(a))) for a in raw.values()]
    out["abstract_chars"] = {"median": st.median(lens), "share_over_600": sum(x > 600 for x in lens) / len(lens)}
    pairs, pos = [], []
    with open(DATA_DIR / "scifact" / "claims_dev.jsonl", encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            for did, sets in (c.get("evidence") or {}).items():
                sents = [norm(s) for s in raw[str(did)]]
                pairs.append((sents, [e["sentences"] for e in sets]))
                pos += [i / max(1, len(sents) - 1) for e in sets for i in e["sentences"]]
    out["n_pairs"] = len(pairs)
    out["rationale_position"] = {"first_third": sum(p < 1 / 3 for p in pos) / len(pos),
                                 "middle_third": sum(1 / 3 <= p < 2 / 3 for p in pos) / len(pos),
                                 "last_third": sum(p >= 2 / 3 for p in pos) / len(pos), "n": len(pos)}

    def visible(shorten):
        """Share of claim-abstract pairs in which a complete gold rationale set survives shortening."""
        hit = 0
        for sents, sets in pairs:
            shown = shorten(" ".join(sents))
            hit += any(all(sents[i] in shown for i in s) for s in sets)
        return hit / len(pairs)

    out["visibility"] = {}
    for n in (350, 600, 1000, 1500):
        out["visibility"][n] = {"prefix": visible(lambda t: _clip(t, n)), "head_tail": visible(lambda t: _clip_abstract(t, n))}
        print("visible", n, {k: round(100 * v, 1) for k, v in out["visibility"][n].items()})
    print(out["abstract_chars"], out["rationale_position"], out["n_pairs"])
    (RESULTS_DIR / "analysis_scifact.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
