"""Streamlit interface for the evidence-retrieving fact-checking agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from factcheck.config import PROVIDERS, RESULTS_DIR, Settings
from factcheck.data import EXAMPLE_CLAIMS, load
from factcheck.llm import ChatLLM, LLMError
from factcheck.pipelines import build_checker
from factcheck.retrieval import build_retriever
from factcheck.wiki import WikipediaTool

st.set_page_config(page_title="Evidence-Retrieving Fact-Checker", page_icon="🔎", layout="wide")

VERDICT_STYLE = {
    "SUPPORTS": ("✅ SUPPORTED", "#1b7f3b", "#e6f4ea"),
    "REFUTES": ("❌ REFUTED", "#b3261e", "#fce8e6"),
    "NOT_ENOUGH_INFO": ("❔ NOT ENOUGH INFO", "#7a5c00", "#fef7e0"),
}
METHOD_LABELS = {
    "agent": "Evidence-retrieving agent (proposed)",
    "single_rag": "Single-shot RAG",
    "llm_only": "LLM only (no retrieval)",
}


@st.cache_resource(show_spinner="Loading Climate-FEVER corpus and building the index…")
def get_index(kind: str):
    corpus, claims = load()
    return corpus, claims, build_retriever(corpus, kind)


def verdict_card(label: str, confidence: float):
    text, fg, bg = VERDICT_STYLE[label]
    st.markdown(
        f"<div style='background:{bg};border-left:6px solid {fg};padding:14px 18px;border-radius:8px'>"
        f"<span style='font-size:1.5rem;font-weight:700;color:{fg}'>{text}</span>"
        f"<span style='float:right;color:{fg};font-weight:600'>confidence {confidence:.0%}</span></div>",
        unsafe_allow_html=True)


def evidence_list(passages, cited_ids=frozenset()):
    for i, p in enumerate(passages, 1):
        star = "⭐ " if p.pid in cited_ids else ""
        st.markdown(f"**[{i}] {star}{p.title}** — {p.text}  \n<span style='color:gray;font-size:0.8rem'>"
                    f"id: {p.pid}</span>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("LLM provider", list(PROVIDERS), index=0)
    pinfo = PROVIDERS[provider]
    model = st.selectbox("Model", pinfo["models"], index=0)
    custom = st.text_input("…or another model id", "")
    if provider != "ollama" and not os.getenv(pinfo["key_env"]):
        key = st.text_input(f"{pinfo['key_env']}", type="password",
                            help="Used only for this session; it is never saved. "
                                 "Better: put it in the .env file.")
        if key:
            os.environ[pinfo["key_env"]] = key
    else:
        st.caption(f"API key loaded from environment ({pinfo['key_env']}).")

    st.divider()
    method = st.radio("Method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    compare = st.checkbox("Compare all three methods", value=False)
    retr = st.selectbox("Retriever", ["bm25", "tfidf", "hybrid"], index=0,
                        help="hybrid = BM25 + dense (if sentence-transformers is installed) with RRF")
    top_k = st.slider("Passages per search (top-k)", 3, 10, 5)
    max_steps = st.slider("Max agent reasoning steps", 1, 6, 4)
    use_wiki = st.checkbox("Also search live Wikipedia (agent only)", value=False)

settings = Settings(provider=provider, model=custom.strip() or model)
corpus, claims, retriever = get_index(retr)

st.title("🔎 Evidence-Retrieving LLM Agent for Automated Fact-Checking")
st.caption(f"Knowledge base: {len(corpus):,} Wikipedia evidence sentences from Climate-FEVER · "
           f"LLM: `{settings.provider}/{settings.model}`")

tab_check, tab_results, tab_corpus, tab_about = st.tabs(
    ["Fact-check a claim", "Evaluation results", "Explore the corpus", "How it works"])

# ----------------------------------------------------------------------------- tab 1
with tab_check:
    example = st.selectbox("Try an example claim", ["(type your own)"] + EXAMPLE_CLAIMS)
    claim = st.text_area("Claim to check", value="" if example.startswith("(") else example, height=80,
                         placeholder="e.g. Volcanoes emit more carbon dioxide than humans do")
    go = st.button("Check claim", type="primary", disabled=not claim.strip())

    if go:
        llm = ChatLLM(settings)
        methods = list(METHOD_LABELS) if compare else [method]
        cols = st.columns(len(methods))
        for col, m in zip(cols, methods):
            with col:
                if compare:
                    st.subheader(METHOD_LABELS[m])
                extra = {"max_steps": max_steps} if m == "agent" else {}
                checker = build_checker(m, llm, retriever, top_k=top_k, **extra)
                if m == "agent" and use_wiki:
                    checker.extra_tools = [WikipediaTool()]
                try:
                    with st.spinner(f"{METHOD_LABELS[m]} is working…"):
                        res = checker.check(claim.strip())
                except LLMError as e:
                    st.error(str(e))
                    continue
                verdict_card(res.label, res.confidence)
                if res.downgraded:
                    st.warning("The model gave a verdict without citing evidence, so the grounding guard "
                               "changed it to NOT ENOUGH INFO.")
                st.markdown(f"**Rationale.** {res.rationale}")
                c1, c2, c3 = st.columns(3)
                c1.metric("Latency", f"{res.latency:.1f} s")
                c2.metric("LLM calls", res.usage.calls + res.usage.cache_hits)
                c3.metric("Tokens", f"{res.usage.total_tokens:,}")
                if res.cited:
                    st.markdown("#### Evidence cited")
                    evidence_list(res.cited)
                if res.pool:
                    with st.expander(f"All retrieved evidence ({len(res.pool)})"):
                        evidence_list(res.pool, {p.pid for p in res.cited})
                if m == "agent":
                    with st.expander("Agent trace", expanded=not compare):
                        for i, t in enumerate(res.trace, 1):
                            if t["step"] == "plan":
                                st.markdown(f"**{i}. Plan** – sub-questions:")
                                for q in t["sub_questions"]:
                                    st.markdown(f"- {q}")
                            elif t["step"] == "search":
                                why = f" — _{t['reason']}_" if t.get("reason") else ""
                                st.markdown(f"**{i}. Search** `{t['query']}` → {len(t['hits'])} hits{why}")
                            else:
                                st.markdown(f"**{i}. Verdict** → `{t['output'].get('label')}`")
                with st.expander("Raw JSON"):
                    st.json(res.to_dict())

# ----------------------------------------------------------------------------- tab 2
with tab_results:
    summaries = sorted(RESULTS_DIR.glob("summary_*.json"))
    if not summaries:
        st.info("No evaluation results yet. Run `python evaluate.py` and refresh this page.")
    for path in summaries:
        s = json.loads(path.read_text())
        cfg = s["config"]
        st.subheader(f"Run '{path.stem.removeprefix('summary_')}': {cfg['provider']}/{cfg['model']}, "
                     f"{cfg['per_class'] * 3} claims")
        rows = []
        for m, r in s["methods"].items():
            rows.append({"Method": r["name"], "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"],
                         "Evidence recall": r["evidence_recall"], "Citation precision": r["citation_precision"],
                         "LLM calls / claim": r["avg_llm_calls"], "Tokens / claim": r["avg_tokens"],
                         "Latency (s)": r["avg_latency_s"]})
        df = pd.DataFrame(rows).set_index("Method")
        st.dataframe(df.style.format(precision=3), use_container_width=True)
        st.bar_chart(df[["Accuracy", "Macro-F1"]])
        for m, r in s["methods"].items():
            with st.expander(f"Confusion matrix – {r['name']}"):
                st.dataframe(pd.DataFrame(r["confusion"]).T.rename_axis("gold \\ predicted"))
    rpath = RESULTS_DIR / "retrieval_results.json"
    if rpath.exists():
        rr = json.loads(rpath.read_text())
        st.subheader(f"Retrieval only (claim as query, {rr['n_claims']} claims)")
        df = pd.DataFrame({name: {f"Recall@{k}": v["recall"][str(k)] for k in rr["k"]}
                           for name, v in rr["retrievers"].items()})
        st.line_chart(df)

# ----------------------------------------------------------------------------- tab 3
with tab_corpus:
    q = st.text_input("Search the evidence corpus", "arctic sea ice extent decline")
    k = st.slider("Results", 5, 30, 10)
    if q:
        for p, score in retriever.search(q, k):
            st.markdown(f"**{p.title}** · score {score:.2f}  \n{p.text}")

# ----------------------------------------------------------------------------- tab 4
with tab_about:
    st.markdown("""
**Pipeline of the proposed agent**

1. **Plan** – the LLM breaks the claim into factual sub-questions and writes keyword queries.
2. **Retrieve** – the claim and each query are searched (BM25 / hybrid); results are merged into an
   evidence pool with reciprocal-rank fusion.
3. **Reason and act** – at each step the LLM reads the pool and either issues a new search for a missing
   sub-question or gives a verdict that cites evidence numbers.
4. **Grounding guard** – a SUPPORTED/REFUTED verdict that cites no retrieved evidence is changed to
   NOT ENOUGH INFO, so every positive verdict is backed by a visible source.

**Baselines:** *LLM only* answers from the model's own knowledge; *Single-shot RAG* retrieves once with the
claim and answers in one call.

**Data:** Climate-FEVER (Diggelmann et al., 2020): 1,535 real-world climate claims with Wikipedia evidence
annotated by experts. All evidence sentences are pooled into one searchable corpus.
""")
