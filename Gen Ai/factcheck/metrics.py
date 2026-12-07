"""Evaluation metrics: label accuracy, macro-F1 and evidence recall@k."""
from __future__ import annotations

from collections import Counter

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")


def classification_report(gold: list[str], pred: list[str]) -> dict:
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0
    per_class = {}
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        if g in confusion and p in confusion[g]:
            confusion[g][p] += 1
    return {"n": n, "accuracy": acc, "macro_f1": sum(v["f1"] for v in per_class.values()) / len(LABELS),
            "per_class": per_class, "confusion": confusion, "pred_distribution": dict(Counter(pred))}


def recall_at_k(gold_sets: list[list[str]], retrieved: list[list[str]], k: int | None) -> float | None:
    """Mean share of gold evidence found among the first k retrieved items (k=None: all retrieved).

    Claims without gold evidence (NOT_ENOUGH_INFO) are skipped. Comparison is case-insensitive.
    """
    vals = []
    for g, r in zip(gold_sets, retrieved):
        if not g:
            continue
        top = {x.lower() for x in (r if k is None else r[:k])}
        vals.append(sum(x.lower() in top for x in g) / len(g))
    return sum(vals) / len(vals) if vals else None


def hit_at_k(gold_sets: list[list[str]], retrieved: list[list[str]], k: int | None) -> float | None:
    """Share of claims with at least one gold evidence item among the first k retrieved."""
    vals = []
    for g, r in zip(gold_sets, retrieved):
        if g:
            top = {x.lower() for x in (r if k is None else r[:k])}
            vals.append(any(x.lower() in top for x in g))
    return sum(vals) / len(vals) if vals else None
