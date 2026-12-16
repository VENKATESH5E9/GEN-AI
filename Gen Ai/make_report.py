"""Write the measured results into README.md and paper/main.tex (no number is typed by hand).

    python make_report.py --tag local

Replaces the text between the AUTO markers with tables built from results/summary_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import re

from factcheck.config import PROJECT_ROOT, RESULTS_DIR

ORDER = ["closed_book", "single_rag", "agent", "agent_decomp"]
DS = {"scifact": "SciFact", "fever": "FEVER"}
TEX_NAME = {"closed_book": "Closed-book LLM", "single_rag": "Single-shot RAG", "agent": "Tool-augmented agent",
            "agent_decomp": "Agent + decomposition"}


def pct(x, dash="–"):
    return dash if x is None else f"{100 * x:.1f}"


def fill(path, name: str, text: str, opening: str, closing: str) -> None:
    src = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(opening.format(name)) + r".*?" + re.escape(closing.format(name)), re.S)
    if not pattern.search(src):
        raise SystemExit(f"marker {name} not found in {path}")
    block = opening.format(name) + "\n" + text.strip("\n") + "\n" + closing.format(name)
    path.write_text(pattern.sub(lambda _: block, src), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="local")
    tag = ap.parse_args().tag
    res = json.loads((RESULTS_DIR / f"summary_{tag}.json").read_text(encoding="utf-8"))["results"]
    full = max(r["n"] for r in res)  # conditions still running are left out
    idx = {(r["dataset"], r["lang"], r["method"]): r for r in res if r["n"] == full}

    # ---- README
    md = ["| Dataset | Method | Accuracy (95% CI) | Macro-F1 | Evidence R@1 | R@5 | R@10 | LLM calls | Tokens | "
          "Median time (s) | p vs closed-book |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        for m in ORDER:
            r = idx.get((ds, "en", m))
            if r:
                rec, (lo, hi), p = r["evidence_recall"] or {}, r["accuracy_ci95"], r["p_vs_closed_book"]
                md.append(f"| {DS[ds]} | {r['name']} | **{pct(r['accuracy'])}** ({pct(lo)}–{pct(hi)}) | "
                          f"{pct(r['macro_f1'])} | {pct(rec.get('1'))} | {pct(rec.get('5'))} | {pct(rec.get('10'))} | "
                          f"{r['avg_model_calls']:.1f} | {r['avg_tokens']:,.0f} | {r['median_latency_s']:.0f} | "
                          f"{'–' if p is None else f'{p:.2f}'} |")
    ml = ["| Dataset | Method | English | Telugu | Hindi |", "|---|---|---|---|---|"]
    for ds in DS:
        for m in ORDER:
            if (ds, "te", m) in idx or (ds, "hi", m) in idx:
                cells = [f"{pct(idx[ds, l, m]['accuracy'])} / {pct(idx[ds, l, m]['macro_f1'])}"
                         if (ds, l, m) in idx else "–" for l in ("en", "te", "hi")]
                ml.append(f"| {DS[ds]} | {idx[ds, 'en', m]['name']} | " + " | ".join(cells) + " |")
    wanted = [(ds, "en", m) for ds in DS for m in ORDER]
    wanted_ml = [(ds, l, m) for ds in DS for l in ("te", "hi") for m in ("closed_book", "agent_decomp")]
    for table, keys in ((md, wanted), (ml, wanted_ml)):
        left = sum(k not in idx for k in keys)
        if left:
            table += ["", f"_Partial: {left} of {len(keys)} conditions are still running and are not shown._"]
    readme = PROJECT_ROOT / "README.md"
    fill(readme, "MAIN", "\n".join(md), "<!-- AUTO:{} -->", "<!-- /AUTO:{} -->")
    fill(readme, "MULTILINGUAL", "\n".join(ml), "<!-- AUTO:{} -->", "<!-- /AUTO:{} -->")

    # ---- paper
    rows = []
    for ds in DS:
        for i, m in enumerate(ORDER):
            r = idx.get((ds, "en", m))
            if not r:
                rows.append(f"{DS[ds] if i == 0 else ''} & {TEX_NAME[m]} & \\multicolumn{{8}}{{c}}{{\\todo{{run in progress}}}}\\\\")
                continue
            rec = r["evidence_recall"] or {}
            rows.append(f"{DS[ds] if i == 0 else ''} & {TEX_NAME[m]} & {pct(r['accuracy'])} "
                        f"({pct(r['accuracy_ci95'][0])}--{pct(r['accuracy_ci95'][1])}) & {pct(r['macro_f1'])} & "
                        + " & ".join(pct(rec.get(k), "--") for k in ("1", "5", "10"))
                        + f" & {r['avg_model_calls']:.1f} & {r['avg_tokens']:,.0f} & {r['median_latency_s']:.0f}\\\\")
        if ds == "scifact":
            rows.append("\\midrule")
    mrows = []
    for ds in DS:
        first = True
        for m, name in (("closed_book", "Closed-book"), ("agent_decomp", "Agent + decomp.")):
            if any((ds, l, m) not in idx for l in ("en", "te", "hi")):
                continue
            cells = [f"{pct(idx[ds, l, m]['accuracy'])} / {pct(idx[ds, l, m]['macro_f1'])}"
                     if (ds, l, m) in idx else "\\todo{pending}" for l in ("en", "te", "hi")]
            mrows.append(f"{DS[ds] if first else ''} & {name} & " + " & ".join(cells) + "\\\\")
            first = False
    paper = PROJECT_ROOT / "paper" / "main.tex"
    fill(paper, "MAIN", "\n".join(rows), "% AUTO:{}", "% /AUTO:{}")
    if mrows and "% AUTO:MULTILINGUAL" in paper.read_text(encoding="utf-8"):  # the table exists only once results do
        fill(paper, "MULTILINGUAL", "\n".join(mrows), "% AUTO:{}", "% /AUTO:{}")
    print("README.md and paper/main.tex updated from", f"results/summary_{tag}.json")


if __name__ == "__main__":
    main()
