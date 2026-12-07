"""Create the result figures used in the README, documentation and paper.

    python make_figures.py            # reads results/*.json, writes results/figures/*.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from factcheck.config import RESULTS_DIR  # noqa: E402

FIG = RESULTS_DIR / "figures"
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
SHORT = {"llm_only": "LLM only", "single_rag": "Single RAG", "agent_no_plan": "Agent (no plan)",
         "agent": "Agent (ours)"}
LAB = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


def retrieval_figure() -> None:
    path = RESULTS_DIR / "retrieval_results.json"
    if not path.exists():
        return
    rr = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for (name, r), c in zip(rr["retrievers"].items(), COLORS):
        ks = rr["k"]
        ax.plot(ks, [100 * r["recall"][str(k)] for k in ks], "o-", color=c, label=f"{name.upper()} recall")
        ax.plot(ks, [100 * r["hit_rate"][str(k)] for k in ks], "s--", color=c, alpha=0.6,
                label=f"{name.upper()} hit rate")
    ax.set_xlabel("k (passages retrieved)")
    ax.set_ylabel("%")
    ax.set_xticks(rr["k"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Gold-evidence retrieval ({rr['n_claims']} claims)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "retrieval_recall.png", dpi=200)
    plt.close(fig)


def method_figures(tag: str = "main") -> None:
    path = RESULTS_DIR / f"summary_{tag}.json"
    if not path.exists():
        return
    s = json.loads(path.read_text())
    methods = list(s["methods"])
    names = [SHORT.get(m, m) for m in methods]

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]
    w = 0.35
    for j, (key, label) in enumerate(metrics):
        vals = [100 * s["methods"][m][key] for m in methods]
        bars = ax.bar([i + (j - 0.5) * w for i in range(len(methods))], vals, w, label=label, color=COLORS[j])
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(range(len(methods)), names)
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"{s['config']['model']} on {s['config']['per_class'] * 3} Climate-FEVER claims", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"methods_{tag}.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3))
    for ax, m in zip(axes if len(methods) > 1 else [axes], methods):
        conf = s["methods"][m]["confusion"]
        mat = [[conf[g][p] for p in LAB] for g in LAB]
        ax.imshow(mat, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, mat[i][j], ha="center", va="center", fontsize=9)
        ax.set_xticks(range(3), ["SUP", "REF", "NEI"])
        ax.set_yticks(range(3), ["SUP", "REF", "NEI"])
        ax.set_xlabel("predicted")
        ax.set_title(SHORT.get(m, m), fontsize=9)
    axes[0].set_ylabel("gold") if len(methods) > 1 else None
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_{tag}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    retrieval_figure()
    for p in RESULTS_DIR.glob("summary_*.json"):
        method_figures(p.stem.removeprefix("summary_"))
    print("figures written to", FIG)
