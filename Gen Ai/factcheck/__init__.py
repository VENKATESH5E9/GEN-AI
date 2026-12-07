"""Evidence-Retrieving LLM Agents for Automated Fact-Checking of Scientific and Technical Claims.

Package layout
--------------
config     – runtime settings (LLM provider, model, limits)
datasets   – SciFact and FEVER loaders (download, corpus, balanced sampling)
retrieval  – BM25 / TF-IDF retrieval over a local corpus
tools      – LangChain tools: scientific corpus, Wikipedia, arXiv, web search + evidence registry
llm        – LangChain chat-model factory (OpenAI-compatible: Groq, Gemini, OpenAI, Ollama)
pipelines  – closed-book LLM, single-shot RAG, tool-augmented agent (with/without claim decomposition)
multilingual – Telugu / Hindi claim translation for the multilingual experiments
metrics    – accuracy, macro-F1, evidence recall@k
"""

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")

__version__ = "2.0.0"
