"""Create result figures for the README, documentation and paper.

    python make_figures.py      # reads results/*.json, writes results/figures/*.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from factcheck.config import RESULTS_DIR  # noqa: E402

FIG = RESULTS_DIR / "figures"
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]
SHORT = {"closed_book": "Closed-book", "single_rag": "Single RAG", "agent": "Agent",
         "agent_decomp": "Agent + decomp."}
LAB = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


def retrieval_figure() -> None:
    path = RESULTS_DIR / "retrieval_scifact.json"
    if not path.exists():
        return
    rr = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(5, 3.3))
    for (name, r), c in zip(rr["retrievers"].items(), COLORS):
        ks = rr["k"]
        ax.plot(ks, [100 * r["recall"][str(k)] for k in ks], "o-", color=c, label=name.upper())
    ax.set_xscale("log")
    ax.set_xticks(rr["k"], [str(k) for k in rr["k"]])
    ax.set_xlabel("k (abstracts retrieved)")
    ax.set_ylabel("Evidence recall@k (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"SciFact: claim-as-query retrieval ({rr['n_claims']} claims, {rr['corpus_size']:,} abstracts)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "retrieval_scifact.png", dpi=200)
    plt.close(fig)


def method_figures(tag: str) -> None:
    path = RESULTS_DIR / f"summary_{tag}.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())["results"]

    # 1) accuracy / macro-F1 per dataset (English)
    datasets = sorted({r["dataset"] for r in res})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        rows = [r for r in res if r["dataset"] == ds and r["lang"] == "en"]
        x = range(len(rows))
        for j, (key, label) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
            bars = ax.bar([i + (j - 0.5) * 0.36 for i in x], [100 * r[key] for r in rows], 0.36, label=label,
                          color=COLORS[j])
            ax.bar_label(bars, fmt="%.0f", fontsize=7)
        ax.set_xticks(list(x), [SHORT.get(r["method"], r["method"]) for r in rows], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(ds.upper() if ds == "fever" else "SciFact", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("%")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"methods_{tag}.png", dpi=200)
    plt.close(fig)

    # 2) multilingual: accuracy by language for each method that has te/hi runs
    ml = [r for r in res if r["lang"] != "en"]
    if ml:
        keys = sorted({(r["dataset"], r["method"]) for r in ml})
        fig, ax = plt.subplots(figsize=(6, 3.4))
        langs = ["en", "te", "hi"]
        for j, lang in enumerate(langs):
            vals = []
            for ds, m in keys:
                hit = [r for r in res if r["dataset"] == ds and r["method"] == m and r["lang"] == lang]
                vals.append(100 * hit[0]["accuracy"] if hit else 0)
            bars = ax.bar([i + (j - 1) * 0.27 for i in range(len(keys))], vals, 0.27,
                          label={"en": "English", "te": "Telugu", "hi": "Hindi"}[lang], color=COLORS[j])
            ax.bar_label(bars, fmt="%.0f", fontsize=7)
        ax.set_xticks(range(len(keys)), [f"{'SciFact' if d == 'scifact' else 'FEVER'}\n{SHORT.get(m, m)}"
                                         for d, m in keys], fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"multilingual_{tag}.png", dpi=200)
        plt.close(fig)

    # 3) confusion matrices (English)
    en = [r for r in res if r["lang"] == "en"]
    if en:
        fig, axes = plt.subplots(len(datasets), 4, figsize=(11, 2.8 * len(datasets)), squeeze=False)
        for row_i, ds in enumerate(datasets):
            rows = [r for r in en if r["dataset"] == ds]
            for col in range(4):
                ax = axes[row_i][col]
                if col >= len(rows):
                    ax.axis("off")
                    continue
                conf = rows[col]["confusion"]
                mat = [[conf[g][p] for p in LAB] for g in LAB]
                ax.imshow(mat, cmap="Blues")
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, mat[i][j], ha="center", va="center", fontsize=9)
                ax.set_xticks(range(3), ["SUP", "REF", "NEI"], fontsize=8)
                ax.set_yticks(range(3), ["SUP", "REF", "NEI"], fontsize=8)
                ax.set_title(f"{ds}: {SHORT.get(rows[col]['method'])}", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"confusion_{tag}.png", dpi=200)
        plt.close(fig)


def claim_grid(tag: str, ds: str = "scifact") -> None:
    """Predicted label of every method for every claim (shaded = correct)."""
    methods = ["closed_book", "single_rag", "agent", "agent_decomp"]
    paths = [RESULTS_DIR / "runs" / tag / f"{ds}_en_{m}.jsonl" for m in methods]
    if not all(p.exists() for p in paths):
        return
    runs = [{r["cid"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} for p in paths]
    cids = list(runs[0])
    if any(set(r) != set(cids) for r in runs):
        return  # a method is still running
    letter = {"SUPPORTS": "S", "REFUTES": "R", "NOT_ENOUGH_INFO": "N", "ERROR": "!"}
    fig, ax = plt.subplots(figsize=(3.5, 1.45))
    for y, r in enumerate(runs):
        for x, c in enumerate(cids):
            ok = r[c]["gold"] == r[c]["label"]
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="#9ecae1" if ok else "white", edgecolor="0.4", lw=0.5))
            ax.text(x + 0.5, y + 0.52, letter[r[c]["label"]], ha="center", va="center", fontsize=7)
    per = len(cids) // 3
    for g, name in enumerate(["Gold: Supports", "Gold: Refutes", "Gold: NEI"]):
        ax.text(g * per + per / 2, -0.35, name, ha="center", va="bottom", fontsize=6.5)
        if g:
            ax.plot([g * per] * 2, [0, 4], color="black", lw=1.6)
    ax.set_xlim(0, len(cids))
    ax.set_ylim(4, 0)
    ax.set_xticks([])
    ax.set_yticks([0.5, 1.5, 2.5, 3.5], ["Closed-book", "Single RAG", "Agent", "Agent+dec."], fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(FIG / f"claims_{ds}_{tag}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"claims_{ds}_{tag}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    retrieval_figure()
    for p in RESULTS_DIR.glob("summary_*.json"):
        method_figures(p.stem.removeprefix("summary_"))
        for ds in ("scifact", "fever"):
            claim_grid(p.stem.removeprefix("summary_"), ds)
    print("figures written to", FIG)
