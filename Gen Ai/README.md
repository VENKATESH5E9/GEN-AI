# Evidence-Retrieving LLM Agents for Automated Fact-Checking

**Course-end project – Generative AI** · M.Tech. (AI & Robotics), III Semester
**Author:** K. Venkatesh (160125763010)

An LLM + RAG application that checks a factual claim the way a human fact-checker would: it
breaks the claim into sub-questions, searches an evidence corpus over several rounds, and returns
**SUPPORTED / REFUTED / NOT ENOUGH INFO** together with the exact evidence sentences it relied on.
The application is evaluated against two baselines (closed-book LLM and single-shot RAG) on the
Climate-FEVER benchmark.

---

## Highlights

- **Agentic RAG:** a plan → search → reason loop. The LLM decides when it has enough evidence and
  what to search for next.
- **Grounded verdicts:** every SUPPORTED/REFUTED answer must cite retrieved evidence. If it doesn't,
  a grounding guard changes the verdict to NOT ENOUGH INFO.
- **Real benchmark:** Climate-FEVER, with 1,535 real-world climate claims and expert-labelled Wikipedia
  evidence. 5,240 evidence sentences are pooled into one searchable corpus.
- **Pluggable LLMs:** Groq (default, free key), Google Gemini, OpenAI or a local Ollama model, all
  through one OpenAI-compatible client.
- **Streamlit web app** with a verdict card, cited evidence, the full agent trace, a side-by-side
  comparison of the three methods, an evaluation dashboard and a corpus explorer.
- **Reproducible evaluation:** fixed-seed balanced sample, cached LLM answers (resumable runs),
  accuracy, macro-F1, evidence recall, citation precision, cost and latency.

## Architecture

```mermaid
flowchart LR
    C[Claim] --> P[LLM planner<br/>sub-questions + queries]
    P --> R[Retriever<br/>BM25 / hybrid RRF]
    C --> R
    R --> E[(Evidence pool<br/>RRF-ranked, top 10)]
    E --> A{LLM reasoner}
    A -- "need more evidence:<br/>new query" --> R
    A -- verdict + citations --> G[Grounding guard]
    G --> V[SUPPORTED / REFUTED /<br/>NOT ENOUGH INFO<br/>+ cited sentences]
    K[(Climate-FEVER corpus<br/>5,240 Wikipedia sentences)] --> R
    W[(Live Wikipedia<br/>optional, app only)] -.-> R
```

| Method | What it does | LLM calls |
|---|---|---|
| LLM only | Answers from the model's own knowledge (closed book) | 1 |
| Single-shot RAG | Retrieves top-k with the claim as query, then one verdict call | 1 |
| **Evidence-retrieving agent (ours)** | Plan → multi-query retrieval → up to 4 reason/search steps → grounded verdict | 2–5 |

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/VENKATESH5E9/GEN-AI.git
cd "GEN-AI/Gen Ai"

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

# API key: get a free one at https://console.groq.com (API Keys -> Create)
copy .env.example .env        # Windows   (macOS/Linux: cp .env.example .env)
# open .env and paste the key after GROQ_API_KEY=
```

The Climate-FEVER data (3 MB) is downloaded automatically the first time you run the app or an
evaluation.

### Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501, choose an example claim (or type your own) and click **Check claim**.
Tick **Compare all three methods** in the sidebar to see the baselines side by side.

### Run the evaluation

```bash
python retrieval_eval.py   # retrieval only, no API key needed (~10 s)
python evaluate.py         # 45 claims x 3 methods with the LLM
python make_figures.py     # charts in results/figures/
```

`evaluate.py` uses 15 claims per label by default, which fits Groq's free daily quota (about 200K
tokens per model per day). If the quota runs out, the script stops and tells you. Every answer
received so far is cached in `.cache/`, so running the same command the next day continues from
where it stopped. Use `--per-class 30` for a larger run, or `--model openai/gpt-oss-120b --tag 120b`
to compare model sizes.

### Run the tests

```bash
pytest -q
```

The tests use a scripted LLM, so they run offline without a key.

## Results

### Retrieval (no LLM)

Gold-evidence retrieval with the claim text as the query, over all 907 non-disputed claims that have
annotated SUPPORTS/REFUTES evidence. *Recall* is the share of gold sentences found. *Hit rate* is the
share of claims with at least one gold sentence found.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| BM25 | 11.2 | 25.0 | 31.5 | 42.7 | 52.4 | 49.7 | 59.8 | 6.0 |
| TF-IDF | 9.3 | 19.2 | 26.8 | 36.2 | 47.2 | 42.9 | 53.3 | 1.1 |

![Retrieval recall](results/figures/retrieval_recall.png)

Even with k = 5, a single claim-as-query search misses all gold evidence for half of the claims.
That is the gap the agent's planned, multi-query search is designed to close.

### Fact-checking (LLM)

The full comparison table is produced by `python evaluate.py` and saved to
`results/summary_main.md`. Charts are saved to `results/figures/` and screenshots of the app to
`docs/screenshots/`.

## Project structure

```
Gen Ai/
├── app.py                 Streamlit application
├── evaluate.py            end-to-end evaluation of the three methods
├── retrieval_eval.py      retrieval-only evaluation (offline)
├── make_figures.py        charts for README / paper
├── factcheck/
│   ├── config.py          providers, models, settings (.env)
│   ├── data.py            Climate-FEVER download, corpus, balanced sampling
│   ├── retrieval.py       BM25, TF-IDF, dense, hybrid (RRF)
│   ├── llm.py             OpenAI-compatible client: retries, JSON parsing, cache
│   ├── prompts.py         prompt templates
│   ├── pipelines.py       LLM-only, single-shot RAG, evidence-retrieving agent
│   ├── wiki.py            optional live Wikipedia search tool
│   └── metrics.py         accuracy, macro-F1, evidence recall, citation precision
├── tests/                 unit tests (offline)
├── results/               metrics (JSON/Markdown) and figures
└── docs/screenshots/      application screenshots
```

## Dataset

T. Diggelmann, J. Boyd-Graber, J. Bulian, M. Ciaramita and M. Leippold, "CLIMATE-FEVER: A Dataset for
Verification of Real-World Climate Claims," *Tackling Climate Change with Machine Learning Workshop
at NeurIPS*, 2020. Data: https://github.com/tdiggelm/climate-fever-dataset

## Limitations

- The corpus pools the evidence sentences annotated for all claims, so it is smaller and more
  on-topic than open Wikipedia. Citation precision is a lower bound, because a relevant sentence may
  have been annotated for a different claim.
- Claims labelled DISPUTED are excluded (three-way classification).
- Results depend on the LLM. They were measured with the model named in each results file.
