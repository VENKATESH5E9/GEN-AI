"""Streamlit interface for the evidence-retrieving fact-checking agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from factcheck.config import PROVIDERS, RESULTS_DIR, Settings
from factcheck.datasets import EXAMPLES, load
from factcheck.llm import MissingKeyError, build_chat_model
from factcheck.pipelines import METHODS, AgentChecker, build_checker
from factcheck.retrieval import BM25Retriever

st.set_page_config(page_title="Scientific Fact-Checking Agent", page_icon="🔎", layout="wide")

VERDICT_STYLE = {
    "SUPPORTS": ("✅ SUPPORTED", "#1b7f3b", "#e6f4ea"),
    "REFUTES": ("❌ REFUTED", "#b3261e", "#fce8e6"),
    "NOT_ENOUGH_INFO": ("❔ NOT ENOUGH INFO", "#7a5c00", "#fef7e0"),
}
SOURCE_BADGE = {"corpus": "📄 SciFact abstract", "wikipedia": "📘 Wikipedia", "arxiv": "📐 arXiv", "web": "🌐 Web"}
TOOL_LABELS = {"corpus": "Scientific corpus (SciFact abstracts)", "wikipedia": "Wikipedia", "arxiv": "arXiv",
               "web": "Web search"}


@st.cache_resource(show_spinner="Loading the SciFact corpus and building the BM25 index…")
def get_corpus():
    docs, _ = load("scifact")
    return docs, BM25Retriever(docs)


def verdict_card(label: str, confidence: float):
    text, fg, bg = VERDICT_STYLE[label]
    st.markdown(
        f"<div style='background:{bg};border-left:6px solid {fg};padding:14px 18px;border-radius:8px'>"
        f"<span style='font-size:1.45rem;font-weight:700;color:{fg}'>{text}</span>"
        f"<span style='float:right;color:{fg};font-weight:600'>confidence {confidence:.0%}</span></div>",
        unsafe_allow_html=True)


def evidence_block(items, cited=frozenset()):
    for e in items:
        star = "⭐ " if e.eid in cited else ""
        link = f" · [open]({e.url})" if e.url else ""
        text = e.text if len(e.text) < 600 else e.text[:600] + "…"
        st.markdown(f"**[{e.eid}] {star}{SOURCE_BADGE.get(e.source, e.source)} — {e.title}**{link}  \n{text}")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("LLM provider", list(PROVIDERS),
                            index=list(PROVIDERS).index(os.getenv("LLM_PROVIDER", "groq")))
    pinfo = PROVIDERS[provider]
    model_name = st.selectbox("Model", pinfo["models"], index=0)
    custom = st.text_input("…or another model id", "")
    if provider != "ollama" and not os.getenv(pinfo["key_env"]):
        key = st.text_input(pinfo["key_env"], type="password",
                            help="Used only in this session and never saved. Better: put it in the .env file.")
        if key:
            os.environ[pinfo["key_env"]] = key
    else:
        st.caption(f"API key loaded from the environment ({pinfo['key_env']}).")
    st.divider()
    method = st.radio("Method", ["agent_decomp", "agent", "single_rag", "closed_book"], format_func=METHODS.get)
    compare = st.checkbox("Compare all four methods", value=False)
    st.markdown("**Agent tools**")
    enabled = tuple(t for t in TOOL_LABELS if st.checkbox(TOOL_LABELS[t], value=True, key=f"tool_{t}"))
    max_calls = st.slider("Max LLM calls per claim (agent)", 2, 10, 6)

settings = Settings(provider=provider, model=custom.strip() or model_name, max_model_calls=max_calls)
docs, retriever = get_corpus()

st.title("🔎 Evidence-Retrieving LLM Agent for Scientific & Technical Fact-Checking")
st.caption(f"LangChain tool-calling agent · tools: {', '.join(TOOL_LABELS[t] for t in enabled) or 'none'} · "
           f"LLM: `{settings.provider}/{settings.model}` · claims in English, Telugu or Hindi")

tab_check, tab_results, tab_corpus, tab_about = st.tabs(
    ["Fact-check a claim", "Evaluation results", "Explore the SciFact corpus", "How it works"])

# ----------------------------------------------------------------------------- fact-check
with tab_check:
    options = (["(type your own)"] + [f"Science · {c}" for c in EXAMPLES["scifact"]]
               + [f"Wikipedia · {c}" for c in EXAMPLES["fever"]]
               + [f"Telugu/Hindi · {c}" for c in EXAMPLES["multilingual"]])
    example = st.selectbox("Try an example claim", options)
    default = "" if example.startswith("(") else example.split(" · ", 1)[1]
    claim = st.text_area("Claim to check (English, తెలుగు or हिन्दी)", value=default, height=80)
    go = st.button("Check claim", type="primary", disabled=not claim.strip())

    if go:
        try:
            model = build_chat_model(settings)
        except MissingKeyError as e:
            st.error(str(e))
            st.stop()
        methods = ["closed_book", "single_rag", "agent", "agent_decomp"] if compare else [method]
        cols = st.columns(len(methods))
        for col, m in zip(cols, methods):
            with col:
                if compare:
                    st.subheader(METHODS[m])
                ds = "scifact" if "corpus" in enabled else "fever"
                checker = build_checker(m, model, settings, ds, retriever if "corpus" in enabled else None,
                                        enabled_tools=enabled)
                try:
                    with st.spinner(f"{METHODS[m]} is working…"):
                        res = checker.check(claim.strip())
                except Exception as e:  # noqa: BLE001
                    st.error(f"{type(e).__name__}: {e}")
                    continue
                verdict_card(res.label, res.confidence)
                if res.downgraded:
                    st.warning("The model gave a verdict without citing evidence, so the grounding guard changed "
                               "it to NOT ENOUGH INFO.")
                if res.hit_call_limit:
                    st.info("The agent reached its call limit; the verdict was made from the evidence collected.")
                st.markdown(f"**Rationale.** {res.rationale}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Latency", f"{res.latency:.1f} s")
                c2.metric("LLM calls", res.model_calls)
                c3.metric("Searches", len(res.registry.calls))
                c4.metric("Tokens", f"{res.tokens:,}")
                if res.sub_claims:
                    st.markdown("#### Sub-claims checked")
                    for i, s in enumerate(res.sub_claims, 1):
                        st.markdown(f"{i}. {s}")
                if res.cited:
                    st.markdown("#### Evidence cited")
                    evidence_block(res.cited)
                if res.registry.items:
                    with st.expander(f"All retrieved evidence ({len(res.registry.items)})"):
                        evidence_block(res.registry.items, {e.eid for e in res.cited})
                if isinstance(checker, AgentChecker):
                    with st.expander("Agent trace", expanded=not compare):
                        for i, t in enumerate(res.trace, 1):
                            if t["step"] == "decompose":
                                st.markdown(f"**{i}. Decompose** into {len(t['sub_claims'])} sub-claims")
                            elif t["step"] == "tool":
                                st.markdown(f"**{i}. `{t['tool']}`** ← “{t['query']}” → "
                                            f"{', '.join(t.get('results', [])) or 'no results'}")
                            else:
                                st.markdown(f"**{i}. Verdict** → `{t['label']}`")
                with st.expander("Raw JSON"):
                    st.json(res.to_dict())

# ----------------------------------------------------------------------------- results
with tab_results:
    summaries = sorted(RESULTS_DIR.glob("summary_*.json"))
    if not summaries:
        st.info("No evaluation results yet. Run `python evaluate.py` and refresh this page.")
    for path in summaries:
        s = json.loads(path.read_text(encoding="utf-8"))
        cfg = s.get("config", {})
        st.subheader(f"Run '{path.stem.removeprefix('summary_')}': {cfg.get('provider')}/{cfg.get('model')}")
        rows = [{"Dataset": r["dataset"], "Lang": r["lang"], "Method": r["name"], "n": r["n"],
                 "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"],
                 "Recall@5": (r["evidence_recall"] or {}).get("5"),
                 "LLM calls": r["avg_model_calls"], "Tokens": r["avg_tokens"], "Median time (s)": r["median_latency_s"]}
                for r in s["results"]]
        st.dataframe(pd.DataFrame(rows).style.format(precision=3), width="stretch", hide_index=True)
        for fig in sorted((RESULTS_DIR / "figures").glob(f"*_{path.stem.removeprefix('summary_')}.png")):
            st.image(str(fig), caption=fig.stem)
    rp = RESULTS_DIR / "figures" / "retrieval_scifact.png"
    if rp.exists():
        st.subheader("Retrieval only (SciFact, claim as query)")
        st.image(str(rp))

# ----------------------------------------------------------------------------- corpus
with tab_corpus:
    q = st.text_input("Search 5,183 SciFact research abstracts", "vitamin D birth weight")
    k = st.slider("Results", 3, 20, 5)
    if q:
        for d, score in retriever.search(q, k):
            st.markdown(f"**{d.title}** · BM25 {score:.1f}  \n{d.text[:500]}…")

# ----------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Tool-augmented agent (LangChain `create_agent`)**

1. *(Optional)* **Claim decomposition**: the LLM splits the claim into 2–4 atomic sub-claims, in English
   even when the claim is in Telugu or Hindi.
2. **Agent loop**: the LLM decides which tool to call with which query. It can use the SciFact research-abstract
   corpus (BM25), Wikipedia, arXiv and web search, and it searches again until it has enough evidence or
   reaches its call limit.
3. **Structured, cited verdict**: the final answer is a `Verdict` object (label, confidence, evidence ids,
   rationale). Every search result carries an id (E1, E2, …) that the verdict must cite.
4. **Grounding guard**: a SUPPORTED/REFUTED verdict that cites no retrieved evidence is changed to
   NOT ENOUGH INFO.

**Baselines:** *Closed-book LLM* answers from the model's memory. *Single-shot RAG* searches once with the claim
and answers in one call.

**Benchmarks:** SciFact (scientific claims, 5,183 abstracts) and FEVER (Wikipedia claims). For Telugu and Hindi,
benchmark claims are machine-translated and checked by the same agent.
""")
