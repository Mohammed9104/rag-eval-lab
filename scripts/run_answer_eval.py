"""Score answers, not just retrieval: citation accuracy and answer coverage.

    python scripts/run_answer_eval.py --retriever dense --generator extractive

The retriever feeds the generator, so a weak retriever shows up as a citation
error here even when the generator is doing its job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_eval_lab.bm25 import BM25Index
from rag_eval_lab.corpus import build_chunks, load_corpus
from rag_eval_lab.dense import DenseIndex
from rag_eval_lab.evaluation import answer_contains, citation_accuracy, load_questions
from rag_eval_lab.generate import Passage, get_generator
from rag_eval_lab.hybrid import reciprocal_rank_fusion

CORPUS = Path("data/corpus.jsonl")
QUESTIONS = Path("data/eval/questions.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", default="dense", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--generator", default="extractive", choices=["extractive", "gemini", "ollama"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    args = parser.parse_args()

    docs = {doc.doc_id: doc for doc in load_corpus(CORPUS)}
    chunks = build_chunks(list(docs.values()))
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    questions = load_questions(QUESTIONS)
    if args.limit:
        questions = questions[: args.limit]

    if args.retriever == "bm25":
        index = BM25Index()
        for chunk in chunks:
            index.add(chunk.chunk_id, f"{chunk.title}. {chunk.text}")
        search = lambda query: [cid for cid, _ in index.search(query, k=args.k)]
    elif args.retriever == "hybrid":
        lexical = BM25Index()
        for chunk in chunks:
            lexical.add(chunk.chunk_id, f"{chunk.title}. {chunk.text}")
        dense = DenseIndex()
        dense.build(
            [chunk.chunk_id for chunk in chunks],
            [f"{chunk.title}. {chunk.text}" for chunk in chunks],
        )

        def search(query: str) -> list[str]:
            first = [cid for cid, _ in lexical.search(query, k=max(args.k * 4, 20))]
            second = [cid for cid, _ in dense.search(query, k=max(args.k * 4, 20))]
            return reciprocal_rank_fusion([first, second], limit=args.k)
    else:
        dense = DenseIndex()
        dense.build(
            [chunk.chunk_id for chunk in chunks],
            [f"{chunk.title}. {chunk.text}" for chunk in chunks],
        )
        search = lambda query: [cid for cid, _ in dense.search(query, k=args.k)]

    generator = get_generator(args.generator)
    rows = []
    for question in questions:
        retrieved = search(question.question)
        passages = [
            Passage(chunk_id=cid, title=by_id[cid].title, text=by_id[cid].text)
            for cid in retrieved
            if cid in by_id
        ]
        answer = generator.answer(question.question, passages)
        rows.append(
            {
                "qid": question.qid,
                "tier": question.tier,
                "answer": answer.text,
                "cited": answer.cited_chunk_ids,
                "citation_correct": citation_accuracy(answer.cited_chunk_ids, question.gold_doc_id),
                "answer_correct": answer_contains(answer.text, question.expected_answer),
                "not_found": answer.text.strip().lower().startswith("not in the corpus"),
            }
        )

    def rate(rows: list[dict], key: str) -> float:
        return sum(1 for row in rows if row[key]) / len(rows) if rows else 0.0

    summary = {
        "retriever": args.retriever,
        "generator": generator.name,
        "questions": len(rows),
        "citation_accuracy": rate(rows, "citation_correct"),
        "answer_contains": rate(rows, "answer_correct"),
        "not_found_rate": rate(rows, "not_found"),
    }
    tiers = {}
    for tier in sorted({row["tier"] for row in rows}):
        subset = [row for row in rows if row["tier"] == tier]
        tiers[tier] = {
            "citation_accuracy": rate(subset, "citation_correct"),
            "answer_contains": rate(subset, "answer_correct"),
        }

    out = Path(f"results/answers-{args.retriever}-{generator.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "by_tier": tiers, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"{len(rows)} questions, {args.retriever} + {generator.name}")
    print("| Run | tier | citation_acc | answer_contains |")
    print("| --- | --- | --- | --- |")
    print(
        f"| {args.retriever} + {generator.name} | all | {summary['citation_accuracy']:.3f} | "
        f"{summary['answer_contains']:.3f} |"
    )
    for tier, scores in tiers.items():
        print(
            f"| {args.retriever} + {generator.name} | {tier} | {scores['citation_accuracy']:.3f} | "
            f"{scores['answer_contains']:.3f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
