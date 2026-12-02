"""Grid evaluation of the RAG pipeline.

    python -m eval.run_eval                      # offline: tfidf / bm25 / hybrid, extractive answers
    EMBED_BASE_URL=... python -m eval.run_eval   # adds dense + hybrid(dense) retrievers
    LLM_BASE_URL=...   python -m eval.run_eval --generator llm

Metrics per configuration:
  hit@k        gold document is in the top-k chunks (retrieval recall)
  mrr          mean reciprocal rank of the gold document
  answer_acc   the expected fact appears in the answer
  citation_ok  the answer cites the gold document
  refusal_acc  unanswerable questions are refused, answerable ones are not
  latency / tokens / cost per question
Results go to results/results.json and a markdown table in results/results.md.
If MLflow is installed, every configuration is also logged as a run.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from rag.core import (
    BM25Retriever,
    EmbeddingRetriever,
    ExtractiveGenerator,
    HybridRetriever,
    LLMGenerator,
    TfidfRetriever,
    chunk,
    load_corpus,
)

ROOT = Path(__file__).resolve().parent.parent


def load_questions() -> list[dict]:
    return [json.loads(l) for l in (ROOT / "eval/questions.jsonl").read_text().splitlines() if l.strip()]


def evaluate(retriever, generator, questions, k: int, min_score: float) -> dict:
    hits, rr, acc, cite, refusal, lat, tok, cost = [], [], [], [], [], [], [], []
    for item in questions:
        results = retriever.search(item["q"], k)
        docs = [c.doc for c, _ in results]
        ans = generator.answer(item["q"], results, min_score)
        answerable = item["doc"] is not None
        refusal.append(ans.refused != answerable)
        lat.append(ans.latency_s)
        tok.append(ans.prompt_tokens + ans.completion_tokens)
        cost.append(ans.cost_usd)
        if answerable:
            hits.append(item["doc"] in docs)
            rr.append(1 / (docs.index(item["doc"]) + 1) if item["doc"] in docs else 0)
            acc.append(item["answer"].lower() in ans.text.lower())
            cite.append(item["doc"] in ans.citations)
    mean = lambda xs: round(statistics.mean(xs), 3) if xs else 0.0
    return {
        f"hit@{k}": mean(hits),
        "mrr": mean(rr),
        "answer_acc": mean(acc),
        "citation_ok": mean(cite),
        "refusal_acc": mean(refusal),
        "avg_latency_ms": round(mean(lat) * 1000, 1),
        "avg_tokens": round(mean(tok), 1),
        "total_cost_usd": round(sum(cost), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["extractive", "llm"], default="extractive")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--chunk-sizes", default="30,60,120")
    ap.add_argument("--min-score", type=float, default=0.12)
    args = ap.parse_args()

    docs = load_corpus(ROOT / "corpus")
    questions = load_questions()
    generator = LLMGenerator() if args.generator == "llm" else ExtractiveGenerator()

    rows = []
    for size in map(int, args.chunk_sizes.split(",")):
        chunks = chunk(docs, size=size, overlap=size // 4)
        tfidf, bm25 = TfidfRetriever(chunks), BM25Retriever(chunks)
        retrievers = [tfidf, bm25, HybridRetriever(tfidf, bm25)]
        if os.getenv("EMBED_BASE_URL"):
            dense = EmbeddingRetriever(chunks)
            retrievers += [dense, HybridRetriever(dense, bm25)]
        for r in retrievers:
            m = evaluate(r, generator, questions, args.k, args.min_score)
            row = {"retriever": r.name, "chunk_size": size, "n_chunks": len(chunks), "generator": generator.name, **m}
            rows.append(row)
            print(json.dumps(row))
            try:
                import mlflow

                mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
                mlflow.set_experiment("rag-eval")
                with mlflow.start_run(run_name=f"{r.name}-c{size}"):
                    mlflow.log_params({k: v for k, v in row.items() if isinstance(v, str) or k in ("chunk_size", "n_chunks")})
                    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in m.items()})
            except ImportError:
                pass

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    best = max(rows, key=lambda r: (r["answer_acc"], r["refusal_acc"], r[f"hit@{args.k}"]))
    print(f"\nbest: {best['retriever']} chunk={best['chunk_size']} answer_acc={best['answer_acc']}")


if __name__ == "__main__":
    main()
