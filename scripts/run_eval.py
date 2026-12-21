"""Run the eval set against a retriever and print a markdown row.

    python scripts/run_eval.py --retriever bm25

Writes per-question detail to results/<retriever>.json so a regression can be
traced to the questions it broke, not just to a dropped average.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_eval_lab.bm25 import BM25Index
from rag_eval_lab.corpus import build_chunks, load_corpus
from rag_eval_lab.dense import DenseIndex
from rag_eval_lab.evaluation import (
    chunk_level_scores,
    gold_chunks,
    load_questions,
    retrieval_scores,
)
from rag_eval_lab.hybrid import reciprocal_rank_fusion
from rag_eval_lab.rerank import CrossEncoderReranker

CORPUS = Path("data/corpus.jsonl")
QUESTIONS = Path("data/eval/questions.jsonl")


def bm25_search(chunks, k):
    index = BM25Index()
    for chunk in chunks:
        index.add(chunk.chunk_id, f"{chunk.title}. {chunk.text}")
    return lambda question: [chunk_id for chunk_id, _ in index.search(question, k=k)]


def dense_search(chunks, k):
    index = DenseIndex()
    index.build(
        [chunk.chunk_id for chunk in chunks],
        [f"{chunk.title}. {chunk.text}" for chunk in chunks],
    )
    return lambda question: [chunk_id for chunk_id, _ in index.search(question, k=k)]


def hybrid_search(chunks, k):
    index = BM25Index()
    for chunk in chunks:
        index.add(chunk.chunk_id, f"{chunk.title}. {chunk.text}")
    dense = DenseIndex()
    dense.build(
        [chunk.chunk_id for chunk in chunks],
        [f"{chunk.title}. {chunk.text}" for chunk in chunks],
    )
    shortlist = max(k * 4, 20)

    def search(question: str) -> list[str]:
        lexical = [chunk_id for chunk_id, _ in index.search(question, k=shortlist)]
        semantic = [chunk_id for chunk_id, _ in dense.search(question, k=shortlist)]
        return reciprocal_rank_fusion([lexical, semantic], limit=k)

    return search


RETRIEVERS = {"bm25": bm25_search, "dense": dense_search, "hybrid": hybrid_search}


def with_rerank(search, chunks, k):
    """Wrap a first-stage search: rerank a shortlist with a cross-encoder."""
    reranker = CrossEncoderReranker()
    by_id = {chunk.chunk_id: f"{chunk.title}. {chunk.text}" for chunk in chunks}

    def reranked(question: str) -> list[str]:
        shortlist = search(question)
        candidates = [(chunk_id, by_id[chunk_id]) for chunk_id in shortlist if chunk_id in by_id]
        return reranker.rerank(question, candidates, limit=k)

    return reranked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", default="bm25", choices=sorted(RETRIEVERS))
    parser.add_argument("--rerank", action="store_true", help="rerank a shortlist with a cross-encoder")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    docs = load_corpus(CORPUS)
    chunks = build_chunks(docs)
    questions = load_questions(QUESTIONS)
    search = RETRIEVERS[args.retriever](chunks, max(args.k, 20) if args.rerank else args.k)
    if args.rerank:
        search = with_rerank(search, chunks, args.k)

    ranked = [search(question.question) for question in questions]
    gold = [question.gold_doc_id for question in questions]
    scores = retrieval_scores(ranked, gold, k=args.k)

    gold_sets = [gold_chunks(question, chunks) for question in questions]
    passage_scores = chunk_level_scores(ranked, gold_sets, k=args.k)
    passage_by_tier: dict[str, dict[str, float]] = {}
    for tier in sorted({question.tier for question in questions}):
        mask = [index for index, question in enumerate(questions) if question.tier == tier]
        passage_by_tier[tier] = chunk_level_scores(
            [ranked[index] for index in mask], [gold_sets[index] for index in mask], k=args.k
        )

    by_tier: dict[str, dict[str, float]] = {}
    for tier in sorted({question.tier for question in questions}):
        mask = [index for index, question in enumerate(questions) if question.tier == tier]
        by_tier[tier] = retrieval_scores(
            [ranked[index] for index in mask], [gold[index] for index in mask], k=args.k
        )
    scores["by_tier"] = by_tier

    detail = []
    for question, results in zip(questions, ranked):
        rank = next(
            (
                position + 1
                for position, chunk_id in enumerate(results)
                if chunk_id.split("#", 1)[0] == question.gold_doc_id
            ),
            None,
        )
        detail.append(
            {
                "qid": question.qid,
                "question": question.question,
                "gold_doc_id": question.gold_doc_id,
                "rank": rank,
                "top_chunk": results[0] if results else None,
            }
        )

    name = f"{args.retriever}-rerank" if args.rerank else args.retriever
    out = Path(args.out or f"results/{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "retriever": name,
                "k": args.k,
                "chunks": len(chunks),
                "scores": scores,
                "passage_scores": passage_scores,
                "detail": detail,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"{len(chunks)} chunks, {len(questions)} questions, k={args.k}")
    print("| Run | tier | hit@1 | hit@5 | MRR |")
    print("| --- | --- | --- | --- | --- |")
    for tier_name, tier_scores in [("all", scores), *by_tier.items()]:
        print(
            f"| {name} | {tier_name} | {tier_scores['hit@1']:.3f} | "
            f"{tier_scores[f'hit@{args.k}']:.3f} | {tier_scores['mrr']:.3f} |"
        )
    print()
    print("| Run | tier | passage hit@1 | passage hit@5 | passage MRR |")
    print("| --- | --- | --- | --- | --- |")
    for tier_name, tier_scores in [("all", passage_scores), *passage_by_tier.items()]:
        print(
            f"| {name} | {tier_name} | {tier_scores['hit@1']:.3f} | "
            f"{tier_scores[f'hit@{args.k}']:.3f} | {tier_scores['mrr']:.3f} |"
        )

    misses = [row["qid"] for row in detail if row["rank"] is None]
    if misses:
        print(f"misses: {', '.join(misses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
