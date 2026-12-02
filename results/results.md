| retriever | chunk_size | n_chunks | generator | hit@3 | mrr | answer_acc | citation_ok | refusal_acc | avg_latency_ms | avg_tokens | total_cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tfidf | 30 | 23 | extractive | 1 | 0.958 | 0.708 | 0.875 | 1 | 0.0 | 0 | 0.0 |
| bm25 | 30 | 23 | extractive | 1 | 0.972 | 0.708 | 0.917 | 1 | 0.0 | 0 | 0.0 |
| hybrid(tfidf+bm25) | 30 | 23 | extractive | 1 | 0.951 | 0.708 | 0.917 | 1 | 0.0 | 0 | 0.0 |
| tfidf | 60 | 13 | extractive | 1 | 0.938 | 0.667 | 0.708 | 0.885 | 0.0 | 0 | 0.0 |
| bm25 | 60 | 13 | extractive | 1 | 0.979 | 0.75 | 0.917 | 1 | 0.0 | 0 | 0.0 |
| hybrid(tfidf+bm25) | 60 | 13 | extractive | 1 | 0.938 | 0.75 | 0.917 | 1 | 0.0 | 0 | 0.0 |
| tfidf | 120 | 12 | extractive | 1 | 0.938 | 0.625 | 0.708 | 0.885 | 0.0 | 0 | 0.0 |
| bm25 | 120 | 12 | extractive | 1 | 0.979 | 0.75 | 0.917 | 1 | 0.0 | 0 | 0.0 |
| hybrid(tfidf+bm25) | 120 | 12 | extractive | 1 | 0.938 | 0.75 | 0.917 | 1 | 0.0 | 0 | 0.0 |
