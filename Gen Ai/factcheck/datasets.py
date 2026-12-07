"""SciFact and FEVER loaders.

* **SciFact** (Wadden et al., 2020): expert-written scientific claims checked against a
  corpus of 5,183 research abstracts. We use the labelled dev split (300 claims).
  Gold evidence = the abstracts annotated with SUPPORT/CONTRADICT rationales.
* **FEVER** (Thorne et al., 2018): claims about Wikipedia entities. We use the labelled
  dev split. Gold evidence = the Wikipedia pages that contain the annotated evidence
  sentences (page-level evidence recall).

Files are downloaded on first use. Official sources are tried first; if they are not
reachable, public GitHub copies of the same files are used and the source is recorded.
"""
from __future__ import annotations

import io
import json
import random
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")

SCIFACT_TARBALL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_MIRRORS = {
    "claims_dev.jsonl": "https://raw.githubusercontent.com/Yibing-Du/adversarial-factcheck/main/scifact/data/claims_dev.jsonl",
    "corpus.jsonl": "https://raw.githubusercontent.com/ZhiweiZhang97/ARSJointModel/master/data/corpus.jsonl",
}
FEVER_SOURCES = [
    ("https://fever.ai/download/fever/paper_dev.jsonl", "paper_dev.jsonl"),  # official, 9,999 claims
    # public copy of a balanced 600-claim subset of the official shared-task dev set
    ("https://raw.githubusercontent.com/thanhdc57/fakeNewsFEVER/main/data/raw/fever_benchmark/shared_task_dev.jsonl",
     "dev_subset.jsonl"),
]


@dataclass
class Doc:
    pid: str      # "sf:4983"
    title: str
    text: str

    def display(self) -> str:
        return f"{self.title}. {self.text}"


@dataclass
class Claim:
    cid: str
    text: str
    label: str
    dataset: str
    gold: list[str] = field(default_factory=list)  # gold evidence ids (sf:<doc> or wiki:<title>)


# ----------------------------------------------------------------------------- download helpers
def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "factcheck-agent/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _scifact_files() -> Path:
    folder = DATA_DIR / "scifact"
    need = ["claims_dev.jsonl", "corpus.jsonl"]
    if all((folder / n).exists() for n in need):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    try:
        print("Downloading SciFact (official release) ...")
        with tarfile.open(fileobj=io.BytesIO(_fetch(SCIFACT_TARBALL, 120)), mode="r:gz") as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if name in need and m.isfile():
                    (folder / name).write_bytes(tar.extractfile(m).read())
        (folder / "SOURCE.txt").write_text(SCIFACT_TARBALL)
    except Exception as e:  # official bucket unavailable -> public copies
        print(f"  official source failed ({e}); using public GitHub copies")
        for name, url in SCIFACT_MIRRORS.items():
            (folder / name).write_bytes(_fetch(url, 120))
        (folder / "SOURCE.txt").write_text("\n".join(SCIFACT_MIRRORS.values()))
    return folder


def _fever_file() -> Path:
    folder = DATA_DIR / "fever"
    for _, name in FEVER_SOURCES:
        if (folder / name).exists():
            return folder / name
    folder.mkdir(parents=True, exist_ok=True)
    last = None
    for url, name in FEVER_SOURCES:
        try:
            print(f"Downloading FEVER dev from {url} ...")
            data = _fetch(url, 120)
            (folder / name).write_bytes(data)
            (folder / "SOURCE.txt").write_text(url)
            return folder / name
        except Exception as e:
            print(f"  failed: {e}")
            last = e
    raise RuntimeError(f"Could not download FEVER: {last}")


def data_source(dataset: str) -> str:
    p = DATA_DIR / dataset / "SOURCE.txt"
    return p.read_text().strip() if p.exists() else "unknown"


# ----------------------------------------------------------------------------- loaders
def load_scifact() -> tuple[list[Doc], list[Claim]]:
    folder = _scifact_files()
    docs = []
    with open(folder / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            docs.append(Doc(pid=f"sf:{d['doc_id']}", title=d["title"].strip(),
                            text=" ".join(s.strip() for s in d["abstract"])))
    claims = []
    with open(folder / "claims_dev.jsonl", encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            ev = c.get("evidence") or {}
            labels = {e["label"] for v in ev.values() for e in v}
            if not ev:
                label = "NOT_ENOUGH_INFO"
            elif labels == {"SUPPORT"}:
                label = "SUPPORTS"
            elif labels == {"CONTRADICT"}:
                label = "REFUTES"
            else:
                continue  # mixed evidence (rare) is ambiguous for 3-way labels
            claims.append(Claim(cid=f"sf-{c['id']}", text=c["claim"].strip(), label=label, dataset="scifact",
                                gold=[f"sf:{d}" for d in ev]))
    return docs, claims


def normalise_wiki_title(t: str) -> str:
    t = t.replace("_", " ").replace("-LRB-", "(").replace("-RRB-", ")").replace("-COLON-", ":")
    t = t.replace("-LSB-", "[").replace("-RSB-", "]")
    return " ".join(t.split()).lower()


def load_fever() -> tuple[list[Doc], list[Claim]]:
    path = _fever_file()
    claims = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            label = {"SUPPORTS": "SUPPORTS", "REFUTES": "REFUTES", "NOT ENOUGH INFO": "NOT_ENOUGH_INFO"}[c["label"]]
            pages = []
            for group in c.get("evidence", []):
                for ann in group:
                    if len(ann) >= 3 and ann[2]:
                        key = "wiki:" + normalise_wiki_title(ann[2])
                        if key not in pages:
                            pages.append(key)
            claims.append(Claim(cid=f"fever-{c['id']}", text=c["claim"].strip(), label=label, dataset="fever",
                                gold=pages))
    return [], claims  # FEVER uses live Wikipedia, not a local corpus


def load(dataset: str) -> tuple[list[Doc], list[Claim]]:
    if dataset == "scifact":
        return load_scifact()
    if dataset == "fever":
        return load_fever()
    raise ValueError(f"Unknown dataset '{dataset}' (use scifact or fever)")


def stratified_sample(claims: list[Claim], per_class: int, seed: int = 42) -> list[Claim]:
    """Balanced sample with `per_class` claims per label (fixed seed, stable order)."""
    rng = random.Random(seed)
    out: list[Claim] = []
    for label in LABELS:
        pool = sorted([c for c in claims if c.label == label], key=lambda c: c.cid)
        rng.shuffle(pool)
        out.extend(pool[:per_class])
    return out


EXAMPLES = {
    "scifact": [
        "0-dimensional biomaterials show inductive properties.",
        "ALDH1 expression is associated with poorer prognosis for breast cancer primary tumors.",
        "Vitamin D deficiency is unrelated to birth weight.",
        "Transformer models replaced recurrent neural networks as the dominant architecture for machine translation.",
    ],
    "fever": [
        "Freddie Highmore starred in a television series.",
        "The Eiffel Tower is located in Berlin.",
        "Python was created by Guido van Rossum.",
    ],
    "multilingual": [
        "విటమిన్ D లోపం జనన బరువుకు సంబంధం లేదు.",   # Telugu
        "एफिल टॉवर बर्लिन में स्थित है।",                 # Hindi
    ],
}
