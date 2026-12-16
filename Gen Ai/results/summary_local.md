Model: `ollama/factcheck-qwen3-4b` · claims per label: 5 · max LLM calls per claim: 6

| Dataset | Lang | Method | n | Accuracy (95% CI) | Macro-F1 | Recall@1 | Recall@5 | Recall@10 | LLM calls | Tool calls | Tokens | Median time (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fever | en | Closed-book LLM | 15 | 46.7 (20.0–73.3) | 46.9 | – | – | – | 1.0 | 0.0 | 516 | 15.0 | 0 |
| fever | en | Single-shot RAG | 15 | 33.3 (13.3–60.0) | 34.5 | 30.0 | 30.0 | 30.0 | 1.0 | 1.0 | 1234 | 46.3 | 0 |
| fever | en | Tool-augmented agent | 15 | 53.3 (26.7–80.0) | 45.7 | 63.3 | 76.7 | 76.7 | 3.7 | 2.1 | 5458 | 126.9 | 0 |
| fever | en | Agent + claim decomposition | 15 | 53.3 (26.7–80.0) | 51.9 | 53.3 | 66.7 | 76.7 | 5.3 | 3.7 | 8104 | 232.3 | 0 |
| scifact | en | Closed-book LLM | 15 | 46.7 (26.7–73.3) | 44.4 | – | – | – | 1.0 | 0.0 | 562 | 20.4 | 0 |
| scifact | en | Single-shot RAG | 15 | 60.0 (33.3–80.0) | 61.7 | 63.3 | 86.7 | 86.7 | 1.0 | 1.0 | 1388 | 58.4 | 0 |
| scifact | en | Tool-augmented agent | 15 | 53.3 (26.7–80.0) | 55.3 | 63.3 | 76.7 | 76.7 | 3.7 | 2.7 | 6940 | 221.6 | 0 |
| scifact | en | Agent + claim decomposition | 15 | 46.7 (20.0–73.3) | 48.3 | 63.3 | 76.7 | 76.7 | 4.9 | 4.3 | 10437 | 350.7 | 0 |
