"""Climate-FEVER data handling.

Climate-FEVER (Diggelmann et al., 2020) contains 1,535 real-world climate
claims. Each claim comes with five Wikipedia sentences that annotators
labelled SUPPORTS / REFUTES / NOT_ENOUGH_INFO with respect to the claim.

We pool all evidence sentences of all claims into one retrieval corpus, so the
system has to *find* the relevant sentences among ~7,600 candidates instead of
being handed them. Claims labelled DISPUTED are excluded from evaluation
because the task is three-way classification.
"""
from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR

SOURCE_URL = (
    "https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/main/dataset/climate-fever.jsonl"
)
RAW_FILE = DATA_DIR / "climate-fever.jsonl"


@dataclass
class Passage:
    pid: str          # e.g. "Global warming:14"
    title: str        # Wikipedia article title
    text: str

    def display(self) -> str:
        return f"[{self.title}] {self.text}"


@dataclass
class Claim:
    cid: str
    text: str
    label: str
    gold_evidence: list[str] = field(default_factory=list)  # pids labelled SUPPORTS/REFUTES


def download(path: Path = RAW_FILE, url: str = SOURCE_URL) -> Path:
    """Download the Climate-FEVER jsonl file once."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Climate-FEVER from {url} ...")
    urllib.request.urlretrieve(url, path)
    return path


def _clean(text: str) -> str:
    return " ".join(text.replace(" ", " ").split()).strip().strip('"').strip()


def load(path: Path = RAW_FILE) -> tuple[list[Passage], list[Claim]]:
    """Return (corpus, claims). Downloads the dataset if needed."""
    download(path)
    passages: dict[str, Passage] = {}
    claims: list[Claim] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            gold = []
            for ev in row["evidences"]:
                pid = ev["evidence_id"]
                if pid not in passages:
                    passages[pid] = Passage(pid=pid, title=ev["article"], text=_clean(ev["evidence"]))
                if ev["evidence_label"] in ("SUPPORTS", "REFUTES"):
                    gold.append(pid)
            claims.append(Claim(cid=str(row["claim_id"]), text=_clean(row["claim"]),
                                label=row["claim_label"], gold_evidence=gold))
    corpus = [p for p in passages.values() if p.text]
    return corpus, claims


def evaluation_claims(claims: list[Claim]) -> list[Claim]:
    """Claims usable for 3-way evaluation (DISPUTED removed)."""
    return [c for c in claims if c.label in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")]


def stratified_sample(claims: list[Claim], per_class: int, seed: int = 42) -> list[Claim]:
    """Balanced sample with `per_class` claims from each label (fixed seed)."""
    rng = random.Random(seed)
    out: list[Claim] = []
    for label in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"):
        pool = sorted([c for c in claims if c.label == label], key=lambda c: int(c.cid))
        rng.shuffle(pool)
        out.extend(pool[:per_class])
    return out


EXAMPLE_CLAIMS = [
    "Global warming is driving polar bears toward extinction",
    "The sun has gone into 'lockdown' which could cause freezing weather, earthquakes and famine",
    "Sea level rise has been slow and a constant, pre-dating industrialization",
    "CO2 is plant food, so more carbon dioxide is good for the planet",
    "Arctic sea ice has been declining in extent over recent decades",
    "Volcanoes emit more carbon dioxide than humans do",
]
