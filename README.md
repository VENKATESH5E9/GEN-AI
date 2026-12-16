# Evidence-Retrieving LLM Agents for Automated Fact-Checking of Scientific and Technical Claims

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VENKATESH5E9/GEN-AI/blob/main/Fact_Checking_Agent.ipynb)

Course-end project, Generative AI · M.Tech. (AI & Robotics), III Semester · K. Venkatesh (160125763010)

A LangChain agent checks a claim by searching research abstracts (SciFact), Wikipedia, arXiv and the web, then answers
**SUPPORTED / REFUTED / NOT ENOUGH INFO** with the sources it used. It is compared with a closed-book LLM that answers
from memory.

| Requirement | Where |
|---|---|
| Tool-augmented LangChain agent (web, Wikipedia, arXiv) | [`factcheck/pipelines.py`](Gen%20Ai/factcheck/pipelines.py), [`factcheck/tools.py`](Gen%20Ai/factcheck/tools.py) |
| Closed-book LLM baseline | [`factcheck/pipelines.py`](Gen%20Ai/factcheck/pipelines.py) |
| Extension: claim decomposition into sub-claims | [`factcheck/pipelines.py`](Gen%20Ai/factcheck/pipelines.py) |
| Extension: Telugu and Hindi claims | [`factcheck/multilingual.py`](Gen%20Ai/factcheck/multilingual.py) |
| FEVER and SciFact | [`factcheck/datasets.py`](Gen%20Ai/factcheck/datasets.py) |
| Label accuracy, macro-F1, evidence recall@k | [`factcheck/metrics.py`](Gen%20Ai/factcheck/metrics.py) |
| Runnable notebook (Colab) | [`Fact_Checking_Agent.ipynb`](Fact_Checking_Agent.ipynb) |
| Web application | [`app.py`](Gen%20Ai/app.py) |
| Paper (IEEE format) | [`paper/`](Gen%20Ai/paper) |

**[Setup, architecture and results →](Gen%20Ai/README.md)**
