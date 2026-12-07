"""Evaluation metrics."""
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
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(LABELS)
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        if g in confusion and p in confusion[g]:
            confusion[g][p] += 1
    return {"n": n, "accuracy": acc, "macro_f1": macro_f1, "per_class": per_class,
            "confusion": confusion, "pred_distribution": dict(Counter(pred))}


def evidence_recall(gold_sets: list[list[str]], retrieved: list[list[str]]) -> float:
    """Mean fraction of annotated gold evidence that appears in the retrieved set.

    Claims without annotated SUPPORTS/REFUTES evidence are skipped.
    """
    vals = []
    for g, r in zip(gold_sets, retrieved):
        if g:
            rs = set(r)
            vals.append(sum(x in rs for x in g) / len(g))
    return sum(vals) / len(vals) if vals else 0.0


def evidence_hit_rate(gold_sets: list[list[str]], retrieved: list[list[str]]) -> float:
    """Share of claims for which at least one gold evidence sentence was retrieved."""
    vals = [any(x in set(r) for x in g) for g, r in zip(gold_sets, retrieved) if g]
    return sum(vals) / len(vals) if vals else 0.0


def citation_precision(gold_sets: list[list[str]], cited: list[list[str]]) -> float:
    """Share of cited passages that annotators marked as SUPPORTS/REFUTES evidence for the claim.

    This is a lower bound: the pooled corpus may contain relevant sentences that were
    annotated for a different claim.
    """
    num = den = 0
    for g, c in zip(gold_sets, cited):
        gs = set(g)
        num += sum(x in gs for x in c)
        den += len(c)
    return num / den if den else 0.0
