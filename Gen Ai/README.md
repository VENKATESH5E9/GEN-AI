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
    A -- tool call --> T4["web_search<br/>general web"]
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
- **One client for every provider.** `ChatOpenAI` with a custom `base_url` works for local Ollama models, Groq,
  Gemini and OpenAI.
- **Structured, cited verdicts.** LangChain `ToolStrategy(Verdict)` returns label, confidence, evidence ids and
  rationale. Every search result gets an id (E1, E2, …) that the verdict must cite.
- **Grounding guard.** A SUPPORTED/REFUTED verdict without a valid citation becomes NOT ENOUGH INFO.
- **Budget control.** `ModelCallLimitMiddleware` caps LLM calls per claim. If the cap is hit, one final call
  decides from the evidence collected so far.
- **No answer-key leakage.** Web results from dataset-hosting sites (Hugging Face, GitHub, Kaggle, …) are dropped,
  and so are opaque redirect links that could hide such a site.
- **Conclusions are kept.** Long abstracts are shortened to their opening and their last sentences, because the finding
  that confirms or contradicts a claim is stated at the end.
- **Failures are visible.** Malformed model output is retried, a claim that still fails counts as wrong, and failed
  searches are logged per claim.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/VENKATESH5E9/GEN-AI.git
cd "GEN-AI/Gen Ai"
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

```

Then choose one LLM back-end.

**Option A: local model, free, no key** (used for the reported results). Install [Ollama](https://ollama.com), then:

```bash
ollama create factcheck-qwen3-4b -f Modelfile      # Qwen3-4B-Instruct, 4-bit, about 2.5 GB
```

Copy `.env.example` to `.env` and set `LLM_PROVIDER=ollama`.

**Option B: hosted model.** Copy `.env.example` to `.env` and paste a Groq, Gemini or OpenAI key. `.env` is
git-ignored. Hosted models answer in seconds instead of minutes.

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
python retrieval_eval.py                                     # SciFact retrieval study, offline, about 10 s
python evaluate.py --provider ollama --tag local             # SciFact + FEVER, English, all 4 methods
python evaluate.py --provider ollama --tag local --langs en te hi --translator groq/openai/gpt-oss-120b
python make_figures.py                                       # charts in results/figures/
python make_report.py --tag local                            # writes the result tables into this README and the paper
```

The Telugu and Hindi claims are already saved in `results/translations/`, so `--translator` is only needed for new
claims. Every prediction is saved as soon as it is made: if the run stops, the same command continues from that point.
Other options: `--dataset`, `--per-class N`, `--methods`, `--model`, `--max-calls N`, `--summary-only`.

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

#### Is the evidence actually shown to the model?

`python analysis_scifact.py` checks whether a shortened abstract still contains a complete gold rationale (209 claim-abstract pairs):

| Characters shown | Opening + end (used) | First characters only |
|---|---|---|
| 350 | 28.2% | 9.1% |
| **600 (used)** | **49.3%** | 24.9% |
| 1,000 | 83.7% | 57.9% |
| 1,500 | 95.7% | 82.8% |

### Fact-checking

Qwen3-4B-Instruct (4-bit) on a laptop CPU through Ollama, temperature 0, 5 claims per label (15 per dataset), same claims
for every method. Accuracy, macro-F1 and recall in %. *p* is the exact McNemar test against the closed-book LLM.

<!-- AUTO:MAIN -->
| Dataset | Method | Accuracy (95% CI) | Macro-F1 | Evidence R@1 | R@5 | R@10 | LLM calls | Tokens | Median time (s) | p vs closed-book |
|---|---|---|---|---|---|---|---|---|---|---|
| SciFact | Closed-book LLM | **46.7** (26.7–73.3) | 44.4 | – | – | – | 1.0 | 562 | 20 | – |
| SciFact | Single-shot RAG | **60.0** (33.3–80.0) | 61.7 | 63.3 | 86.7 | 86.7 | 1.0 | 1,388 | 58 | 0.69 |
| SciFact | Tool-augmented agent | **53.3** (26.7–80.0) | 55.3 | 63.3 | 76.7 | 76.7 | 3.7 | 6,940 | 222 | 1.00 |
| SciFact | Agent + claim decomposition | **46.7** (20.0–73.3) | 48.3 | 63.3 | 76.7 | 76.7 | 4.9 | 10,437 | 351 | 1.00 |
| FEVER | Closed-book LLM | **46.7** (20.0–73.3) | 46.9 | – | – | – | 1.0 | 516 | 15 | – |
| FEVER | Single-shot RAG | **33.3** (13.3–60.0) | 34.5 | 30.0 | 30.0 | 30.0 | 1.0 | 1,234 | 46 | 0.69 |
| FEVER | Tool-augmented agent | **53.3** (26.7–80.0) | 45.7 | 63.3 | 76.7 | 76.7 | 3.7 | 5,458 | 127 | 1.00 |
| FEVER | Agent + claim decomposition | **53.3** (26.7–80.0) | 51.9 | 53.3 | 66.7 | 76.7 | 5.3 | 8,104 | 232 | 1.00 |
<!-- /AUTO:MAIN -->

### Telugu and Hindi claims (accuracy / macro-F1, %)

<!-- AUTO:MULTILINGUAL -->
| Dataset | Method | English | Telugu | Hindi |
|---|---|---|---|---|

_Partial: 8 of 8 conditions are still running and are not shown._
<!-- /AUTO:MULTILINGUAL -->

Per-claim predictions, with every query, retrieved source, citation and rationale, are in `results/runs/local/`.

## Project structure

```
Gen Ai/
├── app.py                 Streamlit application
├── evaluate.py            evaluation: datasets x languages x methods (resumable)
├── retrieval_eval.py      offline SciFact retrieval study
├── make_figures.py        charts for README / paper
├── analysis_scifact.py    retrieval ablation and evidence-visibility study (no LLM)
├── paper_assets.py        extra tables and figures of the paper
├── make_report.py         writes measured results into README and paper
├── Modelfile              local Ollama model definition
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
└── results/               metrics, per-claim predictions, translations, figures
```

## Datasets

- D. Wadden *et al.*, "Fact or Fiction: Verifying Scientific Claims," *EMNLP*, 2020 (SciFact, CC BY-NC 2.0).
- J. Thorne *et al.*, "FEVER: a large-scale dataset for Fact Extraction and VERification," *NAACL*, 2018.

## Limitations

- Telugu and Hindi claims are machine-translated from the English benchmarks, not native-speaker claims,
  and the translations were not checked by a native speaker.
  The exact text used is saved in `results/translations/`.
- FEVER evidence comes from a 2017 Wikipedia dump. The agent reads live Wikipedia, so page-level recall
  compares against pages that may have been renamed or merged since then.
- Web search results change over time, so agent runs are not perfectly reproducible.
- With 15 claims per dataset the confidence intervals are wide, so small differences between methods are not reliable.
- Both benchmarks are older than the LLM, so closed-book answers may partly come from memorised data.
