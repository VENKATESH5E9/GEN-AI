"""Evidence-Retrieving LLM Agents for Automated Fact-Checking.

Package layout
--------------
config     – runtime settings (LLM provider, model, retrieval parameters)
data       – Climate-FEVER download, corpus construction and claim sampling
retrieval  – BM25 / TF-IDF / optional dense retrieval with rank fusion
llm        – OpenAI-compatible chat client with retries, JSON parsing and caching
prompts    – prompt templates for every pipeline
pipelines  – LLM-only baseline, single-shot RAG and the evidence-retrieving agent
wiki       – optional live Wikipedia search tool (used only in the app)
metrics    – accuracy, macro-F1, evidence recall and citation precision
"""

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")

__version__ = "1.0.0"
