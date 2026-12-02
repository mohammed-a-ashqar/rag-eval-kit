# rag-eval-kit

A small RAG pipeline where **every stage is measured**: chunking, retrieval and answer generation are swappable, and a grid evaluation shows which combination is best and what it costs.

```
docs ─► chunk(size, overlap) ─► retriever ─► top-k chunks ─► guard (PII, prompt injection) ─► generator ─► answer + [citations]
                                 tfidf / bm25 / dense                                        extractive / LLM
                                 hybrid (reciprocal rank fusion)                             refuses when context is weak
```

## Evaluation

`eval/questions.jsonl` has 26 questions over a 12-page help centre, including 2 that the documents **cannot** answer (the system must refuse, not hallucinate).

| metric | meaning |
|---|---|
| hit@3 | the gold document is in the top 3 chunks |
| MRR | how high the gold document ranks |
| answer_acc | the expected fact is in the answer |
| citation_ok | the answer cites the right document |
| refusal_acc | refuses unanswerable questions, answers the rest |
| latency, tokens, cost | per question, from the provider's usage data |

Offline results (no API key needed, extractive answers):

| retriever | chunk | hit@3 | MRR | answer_acc | citation_ok | refusal_acc |
|---|---|---|---|---|---|---|
| tfidf | 30 | 1.00 | 0.958 | 0.708 | 0.875 | 1.00 |
| bm25 | 60 | 1.00 | **0.979** | **0.750** | **0.917** | 1.00 |
| hybrid | 60 | 1.00 | 0.938 | 0.750 | 0.917 | 1.00 |
| tfidf | 120 | 1.00 | 0.938 | 0.625 | 0.708 | 0.885 |

Larger chunks hurt TF-IDF (answers get diluted and one unanswerable question slipped through), while BM25 stayed stable. Retrieval is solved on this corpus (hit@3 = 1.0), so the remaining gap is in the answer step, which is where an LLM generator is plugged in.

## Run

```bash
pip install -r requirements.txt
python -m eval.run_eval                                         # offline grid
EMBED_BASE_URL=http://localhost:11434/v1 EMBED_MODEL=nomic-embed-text python -m eval.run_eval
LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=llama-3.1-8b-instant OPENAI_API_KEY=... \
  LLM_PRICE_IN=0.05 LLM_PRICE_OUT=0.08 python -m eval.run_eval --generator llm
pytest -q
```

Dense retrieval works with any OpenAI-compatible embeddings API (OpenAI, Ollama, vLLM), uses FAISS when installed and caches vectors on disk. When MLflow is installed, every configuration is logged as a run. CI fails the build if answer accuracy or refusal accuracy drops.

## Safety

* PII (emails, cards, phones, IBANs) is redacted before text is sent to a model.
* Retrieved chunks that contain instructions ("ignore previous instructions...") are dropped from the context.
* The prompt forces citations and an exact refusal sentence, and the generator skips the LLM call entirely when retrieval confidence is too low.
