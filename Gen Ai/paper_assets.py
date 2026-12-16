"""Build the paper's extra tables (rows inside paper/main.tex) and figures (paper/figures/*.pdf) from the result files.

    python analysis_scifact.py && python paper_assets.py --tag local
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from factcheck.config import PROJECT_ROOT, RESULTS_DIR  # noqa: E402
from make_report import fill  # noqa: E402

PAPER = PROJECT_ROOT / "paper"
METHODS = ["closed_book", "single_rag", "agent", "agent_decomp"]
NAME = {"closed_book": "Closed-book LLM", "single_rag": "Single-shot RAG", "agent": "Tool-augmented agent",
        "agent_decomp": "Agent + decomposition"}
LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
ABB = {"SUPPORTS": "S", "REFUTES": "R", "NOT_ENOUGH_INFO": "N", "ERROR": "!"}
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})


def tex(s: str) -> str:
    for a, b in (("\\", ""), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


def write(name: str, lines: list[str]) -> None:
    """Replace the rows between the AUTO markers of one table in paper/main.tex."""
    fill(PAPER / "main.tex", name, "\n".join(lines), "% AUTO:{}", "% /AUTO:{}")


def rows_of(tag, ds, m):
    p = RESULTS_DIR / "runs" / tag / f"{ds}_en_{m}.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="local")
    tag = ap.parse_args().tag
    A = json.loads((RESULTS_DIR / "analysis_scifact.json").read_text())
    S = json.loads((RESULTS_DIR / f"summary_{tag}.json").read_text(encoding="utf-8"))["results"]
    full = max(r["n"] for r in S)
    S = {(r["dataset"], r["method"]): r for r in S if r["lang"] == "en" and r["n"] == full}
    runs = {(ds, m): rows_of(tag, ds, m) for ds in ("scifact", "fever") for m in METHODS if (ds, m) in S}

    # retrieval ablation
    best = {k: max(v["recall"][k] for v in A["ablation"].values()) for k in ("1", "3", "5", "10", "20", "50")}
    out = []
    for n, v in A["ablation"].items():
        cells = [f"\\textbf{{{100 * x:.1f}}}" if abs(x - best[k]) < 1e-9 else f"{100 * x:.1f}" for k, x in v["recall"].items()]
        out.append(f"{n} & " + " & ".join(cells) + f" & {100 * v['r5_ci'][0]:.1f}--{100 * v['r5_ci'][1]:.1f}\\\\")
    write("retrieval", out)
    write("groups", [f"{g.replace('SUPPORTS', 'Supported claims').replace('REFUTES', 'Refuted claims').replace('short (<= ', 'Short (at most ').replace('long (> ', 'Long (over ').replace('one gold', 'One gold').replace('several gold', 'Several gold')} "
                         f"& {v['n']} & {100 * v['1']:.1f} & {100 * v['5']:.1f} & {100 * v['10']:.1f}\\\\"
                         for g, v in A["by_group"].items()])

    # per-class results
    out = []
    for ds in ("scifact", "fever"):
        ms = [m for m in METHODS if (ds, m) in S]
        for i, m in enumerate(ms):
            pc = S[ds, m]["per_class"]
            cells = [f"{100 * pc[l][k]:.0f}" for l in LABELS for k in ("precision", "recall", "f1")]
            out.append(f"{({'scifact': 'SciFact', 'fever': 'FEVER'}[ds]) if i == 0 else ''} & {NAME[m]} & " + " & ".join(cells) + "\\\\")
        if ds == "scifact":
            out.append("\\midrule")
    write("perclass", out)

    # tool use
    tools = ["search_scientific_corpus", "search_wikipedia", "search_arxiv", "web_search"]
    out = []
    for m in ("agent", "agent_decomp"):
        R = runs.get(("scifact", m))
        if R:
            T = [t for r in R for t in r["trace"] if t["step"] == "tool"]
            c, f = Counter(t["tool"] for t in T), Counter(next(t["tool"] for t in r["trace"] if t["step"] == "tool") for r in R)
            e = Counter(t["tool"] for t in T if not t.get("results"))
            for label, d in (("searches", c), ("first search", f), ("empty", e)):
                out.append(f"{NAME[m] if label == 'searches' else ''} & {label} & " + " & ".join(str(d.get(t, 0)) for t in tools)
                           + f" & {sum(d.values())}\\\\")
            if m == "agent":
                out.append("\\midrule")
    write("tools", out)

    # appendix: all claims with predictions
    for ds in ("scifact", "fever"):
        ms = [m for m in METHODS if (ds, m) in S]
        by = {m: {r["cid"]: r for r in runs[ds, m]} for m in ms}
        out = []
        for i, r in enumerate(runs[ds, ms[0]], 1):
            cells = []
            for m in METHODS:
                if m not in ms:
                    cells.append("\\todo{--}")
                else:
                    p = by[m][r["cid"]]
                    cells.append(f"\\textbf{{{ABB[p['label']]}}}" if p["label"] == p["gold"] else ABB[p["label"]])
            out.append(f"{i} & {tex(r['claim_en'])} & {ABB[r['gold']]} & " + " & ".join(cells) + "\\\\")
        write(f"claims_{ds}", out)

    # figure: visibility of evidence
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    n = [int(k) for k in A["visibility"]]
    ax.plot(n, [100 * A["visibility"][str(k)]["head_tail"] for k in n], "o-", color="#1f4e79", label="opening + end (used)")
    ax.plot(n, [100 * A["visibility"][str(k)]["prefix"] for k in n], "s--", color="#c55a11", label="first characters only")
    for k in n:
        v = A["visibility"][str(k)]
        ax.annotate(f"{100 * v['head_tail']:.0f}", (k, 100 * v["head_tail"]), (0, 5), textcoords="offset points", ha="center", fontsize=7)
        ax.annotate(f"{100 * v['prefix']:.0f}", (k, 100 * v["prefix"]), (0, -11), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xlabel("Characters shown per abstract")
    ax.set_ylabel("Pairs with full rationale (%)")
    ax.set_xticks(n)
    ax.set_ylim(-5, 108)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(PAPER / "figures" / "visibility.pdf")

    # figure: confusion matrices on SciFact
    ms = [m for m in METHODS if ("scifact", m) in S]
    fig, axes = plt.subplots(1, len(ms), figsize=(7.1, 2.25))
    for ax, m in zip(axes, ms):
        c = S["scifact", m]["confusion"]
        mat = [[c[g][p] for p in LABELS] for g in LABELS]
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=6)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, mat[i][j], ha="center", va="center", fontsize=9, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3), ["Sup", "Ref", "NEI"])
        ax.set_yticks(range(3), ["Sup", "Ref", "NEI"] if ax is axes[0] else ["", "", ""])
        ax.set_xlabel("Predicted")
        ax.set_title(NAME[m], fontsize=8)
    axes[0].set_ylabel("Gold")
    fig.tight_layout(pad=0.4)
    fig.savefig(PAPER / "figures" / "confusion.pdf")

    # figure: tokens per claim (each dot is one claim)
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for y, m in enumerate(ms):
        R = runs["scifact", m]
        for k, r in enumerate(R):
            ok = r["gold"] == r["label"]
            ax.plot(r["tokens"], y + (k % 5 - 2) * 0.09, "o" if ok else "x", color="#1f4e79" if ok else "#c55a11", ms=4,
                    label={True: "correct", False: "wrong"}[ok] if y == 0 and k in (next(i for i, q in enumerate(R) if (q["gold"] == q["label"]) == ok),) else None)
    ax.set_xscale("log")
    ax.set_xticks([500, 1000, 2000, 5000, 10000], ["500", "1k", "2k", "5k", "10k"])
    ax.minorticks_off()
    ax.set_yticks(range(len(ms)), ["Closed-book", "Single RAG", "Agent", "Agent+dec."])
    ax.invert_yaxis()
    ax.set_xlabel("Tokens per claim (log scale)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(PAPER / "figures" / "tokens.pdf")
    print("paper/main.tex and paper/figures updated")


if __name__ == "__main__":
    main()
