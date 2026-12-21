"""Metrics for the eval set.

Retrieval is scored on passages (chunk ids); citations are scored on documents,
because citing any passage of the right paper is a correct citation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

NORMALIZE = re.compile(r"[^a-z0-9 ]+")


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    gold_doc_id: str
    expected_answer: str
    tier: str = "precise"


def load_questions(path: str | Path) -> list[Question]:
    questions: list[Question] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            questions.append(
                Question(
                    qid=row["qid"],
                    question=row["question"],
                    gold_doc_id=row["gold_doc_id"],
                    expected_answer=row["expected_answer"],
                    tier=row.get("tier", "precise"),
                )
            )
    return questions


def normalize(text: str) -> str:
    return " ".join(NORMALIZE.sub(" ", text.lower()).split())


def doc_id_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


def retrieval_scores(
    ranked_chunk_ids: list[list[str]], gold_doc_ids: list[str], k: int = 5
) -> dict[str, float]:
    """hit@1, hit@k and MRR over one ranked list per question."""
    if len(ranked_chunk_ids) != len(gold_doc_ids):
        raise ValueError("need one ranked list per question")
    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks = []
    for ranked, gold in zip(ranked_chunk_ids, gold_doc_ids):
        ranks = [position + 1 for position, chunk in enumerate(ranked) if doc_id_of(chunk) == gold]
        if ranks:
            hits_at_k += 1
            hits_at_1 += int(ranks[0] == 1)
            reciprocal_ranks.append(1.0 / ranks[0])
        else:
            reciprocal_ranks.append(0.0)
    total = len(gold_doc_ids)
    return {
        "hit@1": hits_at_1 / total,
        f"hit@{k}": hits_at_k / total,
        "mrr": mean(reciprocal_ranks),
    }


def answer_contains(answer: str, expected: str) -> bool:
    return normalize(expected) in normalize(answer)


def citation_accuracy(cited_chunk_ids: list[str], gold_doc_id: str) -> bool:
    return any(doc_id_of(chunk) == gold_doc_id for chunk in cited_chunk_ids)


def gold_chunks(question: Question, chunks: list) -> set[str]:
    """The chunk ids whose text actually contains the expected answer.

    Document-level scoring flatters a retriever: any chunk of the right paper
    counts. Chunk-level scoring asks the harder question, whether the passage
    with the answer was found.
    """
    target = normalize(question.expected_answer)
    return {
        chunk.chunk_id
        for chunk in chunks
        if chunk.doc_id == question.gold_doc_id and target in normalize(chunk.text)
    }


def chunk_level_scores(
    ranked_chunk_ids: list[list[str]], gold_sets: list[set[str]], k: int = 5
) -> dict[str, float]:
    """hit@1, hit@k and MRR against the specific chunks that hold the answer."""
    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    for ranked, gold in zip(ranked_chunk_ids, gold_sets):
        ranks = [position + 1 for position, chunk in enumerate(ranked) if chunk in gold]
        if ranks:
            hits_at_k += 1
            hits_at_1 += int(ranks[0] == 1)
            reciprocal_ranks.append(1.0 / ranks[0])
        else:
            reciprocal_ranks.append(0.0)
    total = len(gold_sets)
    return {
        "hit@1": hits_at_1 / total,
        f"hit@{k}": hits_at_k / total,
        "mrr": mean(reciprocal_ranks),
    }
