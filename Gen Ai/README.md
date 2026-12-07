# Evidence-Retrieving LLM Agents for Automated Fact-Checking of Scientific and Technical Claims

**Course-end project – Generative AI** · M.Tech. (AI & Robotics), III Semester
**Author:** K. Venkatesh (160125763010)

A **LangChain tool-augmented agent** checks scientific and technical claims. It searches a corpus of
research abstracts, **Wikipedia**, **arXiv** and the **web**, then returns **SUPPORTED / REFUTED / NOT ENOUGH
INFO** with the exact sources it relied on. It is compared with a **closed-book LLM** (no retrieval) and
single-shot RAG on **SciFact** and **FEVER**, using **label accuracy, macro-F1 and evidence recall@k**.

Extensions:
- **Claim decomposition:** complex claims are split into atomic sub-claims, which the agent verifies one by one.
- **Multilingual claims:** the same agent checks claims written in **Telugu** and **Hindi**.

---

## Architecture

```mermaid
flowchart LR
    C["Claim<br/>(EN / తెలుగు / हिन्दी)"] --> D["Claim decomposition<br/>(optional, LLM)"]
    D --> A{"LangChain agent<br/>create_agent + LLM"}
    C --> A
    A -- tool call --> T1["search_scientific_corpus<br/>BM25 · 5,183 SciFact abstracts"]
    A -- tool call --> T2["search_wikipedia<br/>MediaWiki API"]
    A -- tool call --> T3["search_arxiv<br/>arXiv API"]
    A -- tool call --> T4["web_search<br/>DuckDuckGo"]
    T1 & T2 & T3 & T4 --> R[("Evidence registry<br/>E1, E2, … in retrieval order")]
    R --> A
    A -- "Verdict (structured output)" --> G["Grounding guard"]
    G --> V["SUPPORTED / REFUTED / NOT ENOUGH INFO<br/>+ cited evidence + rationale"]
```

| Method | Retrieval | LLM calls |
|---|---|---|
| Closed-book LLM | none (model memory) | 1 |
| Single-shot RAG | one search with the claim (SciFact corpus / Wikipedia) | 1 |
| Tool-augmented agent | the agent chooses tools and queries, up to the call limit | 2–6 |
| Agent + claim decomposition | decomposition step, then the agent | 3–7 |

Key design points:
- **One client for every provider.** `ChatOpenAI` with a custom `base_url` works for Groq (default, free key),
  Gemini, OpenAI and local Ollama models.
- **Structured, cited verdicts.** LangChain `ToolStrategy(Verdict)` returns label, confidence, evidence ids and
  rationale. Every search result gets an id (E1, E2, …) that the verdict must cite.
- **Grounding guard.** A SUPPORTED/REFUTED verdict without a valid citation becomes NOT ENOUGH INFO.
- **Budget control.** `ModelCallLimitMiddleware` caps LLM calls per claim. If the cap is hit, one final call
  decides from the evidence collected so far.
- **No answer-key leakage.** Web results from dataset-hosting sites (Hugging Face, GitHub, Kaggle, …) are dropped.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/VENKATESH5E9/GEN-AI.git
cd "GEN-AI/Gen Ai"
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env        # Windows   (macOS/Linux: cp .env.example .env)
# open .env and paste your free Groq key (https://console.groq.com -> API Keys) after GROQ_API_KEY=
```

SciFact and FEVER are downloaded automatically on first use. The official sources are tried first, then
public copies; the source used is written to `data/<dataset>/SOURCE.txt`.

### Run the app

```bash
streamlit run app.py
```

Choose an example (scientific, Wikipedia, Telugu or Hindi) or type a claim, then click **Check claim**. In the
sidebar you can switch tools on and off, pick the method, or tick **Compare all four methods**.

### Run the evaluation

```bash
python retrieval_eval.py                    # SciFact retrieval study, offline, ~10 s
python evaluate.py                          # SciFact + FEVER, English, 4 methods, 5 claims per label
python evaluate.py --langs en te hi         # adds the Telugu and Hindi experiment
python make_figures.py                      # charts in results/figures/
```

Options: `--dataset scifact|fever|both`, `--per-class N`, `--methods …`, `--model openai/gpt-oss-120b`,
`--max-calls N`, `--tag NAME`, `--summary-only`.

**Quota note.** The agent uses roughly 5–10K tokens per claim. Groq's free tier allows about 200K tokens per
model per day. Every prediction is saved as soon as it is made, so if the quota runs out the script stops,
and running the same command later continues from that point. Groq's pay-as-you-go tier removes the wait for a
very small cost.

### Run the tests

```bash
pytest -q
```

The tests are offline. A local mock of an OpenAI-compatible API drives the real LangChain agent, tool calling,
structured output, the call-limit fallback and the grounding guard.

## Results

### Retrieval (SciFact, no LLM)

Claim text as the query over the 5,183 abstracts, for the 188 dev claims with gold evidence:

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 | 69.6 | 82.6 | 87.0 | 93.6 | 94.4 | 95.4 | 7.3 |
| TF-IDF | 62.6 | 79.8 | 85.6 | 89.6 | 92.9 | 96.4 | 4.3 |

![SciFact retrieval](results/figures/retrieval_scifact.png)

### Fact-checking (LLM)

Produced by `python evaluate.py`. The tables are in `results/summary_main.md`, the charts in
`results/figures/`, and the app screenshots in `docs/screenshots/`.

## Project structure

```
Gen Ai/
├── app.py                 Streamlit application
├── evaluate.py            evaluation: datasets x languages x methods (resumable)
├── retrieval_eval.py      offline SciFact retrieval study
├── make_figures.py        charts for README / paper
├── factcheck/
│   ├── config.py          providers, models, limits (.env)
│   ├── datasets.py        SciFact + FEVER loaders, balanced sampling
│   ├── retrieval.py       BM25 / TF-IDF over the local corpus
│   ├── tools.py           LangChain tools (corpus, Wikipedia, arXiv, web) + evidence registry
│   ├── llm.py             LangChain chat-model factory
│   ├── pipelines.py       closed-book, single-shot RAG, LangChain agent (+ decomposition)
│   ├── multilingual.py    Telugu / Hindi claim translation (cached)
│   └── metrics.py         accuracy, macro-F1, evidence recall@k
├── tests/                 offline tests with a mock OpenAI-compatible server
├── paper/                 IEEE paper source (LaTeX) + Word converter
├── results/               metrics, translations, figures
└── docs/screenshots/      application screenshots
```

## Datasets

- D. Wadden *et al.*, "Fact or Fiction: Verifying Scientific Claims," *EMNLP*, 2020 (SciFact, CC BY-NC 2.0).
- J. Thorne *et al.*, "FEVER: a large-scale dataset for Fact Extraction and VERification," *NAACL*, 2018.

## Limitations

- Telugu and Hindi claims are machine-translated from the English benchmarks, not native-speaker claims.
  The exact text used is saved in `results/translations/`.
- FEVER evidence comes from a 2017 Wikipedia dump. The agent reads live Wikipedia, so page-level recall
  compares against pages that may have been renamed or merged since then.
- Web search results change over time, so agent runs are not perfectly reproducible.
- Sample sizes are small because of API quotas.
