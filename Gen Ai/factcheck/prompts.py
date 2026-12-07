"""Prompt templates. All prompts ask for a single JSON object so replies can be parsed reliably."""

LABEL_GUIDE = """Labels:
- SUPPORTS: the evidence clearly confirms the claim.
- REFUTES: the evidence clearly contradicts the claim.
- NOT_ENOUGH_INFO: the evidence is unrelated, insufficient or only loosely connected."""

SYSTEM = (
    "You are a careful scientific fact-checker. You judge claims about climate and the "
    "environment strictly on the evidence you are given, never on popularity or tone."
)

LLM_ONLY = """Decide whether the claim below is true, using only your own knowledge.

Claim: "{claim}"

{labels}

Reply with JSON only:
{{"label": "SUPPORTS|REFUTES|NOT_ENOUGH_INFO", "confidence": 0.0-1.0, "rationale": "one or two sentences"}}"""

SINGLE_RAG = """Decide whether the evidence supports or refutes the claim.

Claim: "{claim}"

Evidence:
{evidence}

{labels}
Base your decision only on the evidence above. Cite the evidence numbers you relied on.

Reply with JSON only:
{{"label": "SUPPORTS|REFUTES|NOT_ENOUGH_INFO", "confidence": 0.0-1.0, "evidence_ids": [numbers], "rationale": "one or two sentences"}}"""

PLAN = """You are planning how to fact-check a claim with a search engine over Wikipedia sentences.

Claim: "{claim}"

Break the claim into the key factual sub-questions that must be checked, and write a short
keyword search query for each (at most {n} queries). Use specific scientific terms and
entities; avoid repeating the claim verbatim.

Reply with JSON only:
{{"sub_questions": ["..."], "queries": ["..."]}}"""

AGENT_STEP = """You are fact-checking a claim by searching a corpus of Wikipedia sentences.

Claim: "{claim}"

Sub-questions to resolve:
{sub_questions}

Searches done so far: {history}

Evidence collected so far:
{evidence}

{labels}

Choose ONE action:
1. If the evidence is not yet sufficient and another search could help, search again with a NEW
   query that targets a missing sub-question:
   {{"action": "search", "query": "...", "reason": "what is still missing"}}
2. Otherwise give the verdict, citing the evidence numbers that justify it:
   {{"action": "verdict", "label": "SUPPORTS|REFUTES|NOT_ENOUGH_INFO", "confidence": 0.0-1.0,
     "evidence_ids": [numbers], "rationale": "two or three sentences"}}
{force}
Reply with JSON only."""

FORCE_VERDICT = "\nThis is the final step: you MUST choose action 2 (verdict) now."
