"""Telugu / Hindi versions of benchmark claims for the multilingual experiments.

The benchmarks are English-only, so evaluation claims are machine-translated with an LLM
(``evaluate.py --translator``, temperature 0) and cached in ``results/translations/<dataset>_<lang>.jsonl``.
The cached file is part of the results, so anyone can inspect (or correct) the exact
Telugu/Hindi text that was evaluated.
"""
from __future__ import annotations

import json

from .config import RESULTS_DIR

LANGS = {"en": "English", "te": "Telugu", "hi": "Hindi"}


def _cache_path(dataset: str, lang: str):
    return RESULTS_DIR / "translations" / f"{dataset}_{lang}.jsonl"


def load_translations(dataset: str, lang: str) -> dict[str, str]:
    p = _cache_path(dataset, lang)
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["cid"]] = row["text"]
    return out


def translate_claims(model, claims, dataset: str, lang: str) -> dict[str, str]:
    """Return {cid: translated claim}; translates only claims not yet in the cache."""
    if lang == "en":
        return {c.cid: c.text for c in claims}
    cache = load_translations(dataset, lang)
    p = _cache_path(dataset, lang)
    p.parent.mkdir(parents=True, exist_ok=True)
    for c in claims:
        if c.cid in cache:
            continue
        msgs = [("system", f"You are a professional translator. Translate the user's sentence into {LANGS[lang]} "
                           f"({lang}) script. Keep scientific terms, gene/drug names, numbers and proper nouns "
                           "accurate (transliterate or keep them in English where that is usual). Output only the "
                           "translation."),
                ("user", c.text)]
        text = str(model.invoke(msgs).content).strip().strip('"')
        cache[c.cid] = text
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"cid": c.cid, "en": c.text, "text": text,
                                 "translator": getattr(model, "model_name", "")}, ensure_ascii=False) + "\n")
    return cache
