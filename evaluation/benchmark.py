"""Repeatable retrieval benchmark on a small, synthetic twelve-document corpus.

Run from repository root: python -m evaluation.benchmark
The benchmark measures document relevance, not factual answer quality.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from app.core import Retriever, Store

ROOT = Path(__file__).resolve().parents[1]


def score_mode(retriever, chunks, questions, mode, k):
    rows = []
    for example in questions:
        expected = set(example["documents"])
        start = time.perf_counter()
        hits = retriever.search(example["question"], chunks, mode, k)
        ms = (time.perf_counter() - start) * 1000
        retrieved = list(dict.fromkeys(hit["filename"] for hit in hits))
        relevant = expected & set(retrieved)
        ranks = [i + 1 for i, name in enumerate(retrieved) if name in expected]
        rows.append({"question": example["question"], "expected": sorted(expected),
                     "retrieved": retrieved, "recall": len(relevant) / len(expected),
                     "precision_at_k": len(relevant) / k,
                     "hit": float(bool(relevant)), "mrr": 1 / ranks[0] if ranks else 0,
                     "ms": ms})
    metrics = {
        "queries": len(rows), "recall_at_k": round(statistics.mean(r["recall"] for r in rows), 4),
        "precision_at_k": round(statistics.mean(r["precision_at_k"] for r in rows), 4),
        "hit_rate_at_k": round(statistics.mean(r["hit"] for r in rows), 4),
        "mrr": round(statistics.mean(r["mrr"] for r in rows), 4),
        "median_retrieval_ms": round(statistics.median(r["ms"] for r in rows), 2),
        "max_retrieval_ms": round(max(r["ms"] for r in rows), 2),
    }
    return {"metrics": metrics, "examples": rows}


def run(k=3):
    questions = json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as directory:
        store = Store(Path(directory) / "benchmark.sqlite")
        for p in sorted((ROOT / "sample_documents").glob("*.md")):
            store.add(p.name, p.read_bytes())
        chunks = store.chunks()
        retriever = Retriever()
        result = {"dataset": "Fictional Northstar Systems policy corpus", "documents": len(store.documents()),
                  "chunks": len(chunks), "k": k, "embedding_mode": "tfidf",
                  "note": "Synthetic retrieval-only benchmark; not real-world accuracy or neural LLM evaluation.",
                  "strategies": {mode: score_mode(retriever, chunks, questions, mode, k)
                                 for mode in ("keyword", "vector", "hybrid")}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--output", default="evaluation/results.json")
    args = parser.parse_args()
    result = run(args.k)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['documents']} documents | {result['chunks']} chunks | top-{result['k']}")
    for strategy, value in result["strategies"].items():
        m = value["metrics"]
        print(f"{strategy:8s} recall={m['recall_at_k']:.1%} hit={m['hit_rate_at_k']:.1%} "
              f"MRR={m['mrr']:.3f} precision={m['precision_at_k']:.1%} median={m['median_retrieval_ms']}ms")
