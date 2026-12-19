from dataclasses import FrozenInstanceError

import pytest

from rag_eval_lab.evaluation import (
    Question,
    answer_contains,
    citation_accuracy,
    doc_id_of,
    retrieval_scores,
)


def test_retrieval_scores_perfect_run():
    scores = retrieval_scores([["a#0", "b#0"], ["c#1"]], ["a", "c"], k=2)
    assert scores["hit@1"] == 1.0
    assert scores["hit@2"] == 1.0
    assert scores["mrr"] == 1.0


def test_retrieval_scores_ranked_second():
    scores = retrieval_scores([["b#0", "a#2"]], ["a"], k=2)
    assert scores["hit@1"] == 0.0
    assert scores["hit@2"] == 1.0
    assert scores["mrr"] == pytest.approx(0.5)


def test_retrieval_scores_miss():
    scores = retrieval_scores([["b#0"]], ["a"], k=1)
    assert scores["hit@1"] == 0.0
    assert scores["mrr"] == 0.0


def test_answer_contains_ignores_punctuation_and_case():
    assert answer_contains("The answer is BGE-M3.", "bge m3")
    assert not answer_contains("BM25", "bge m3")


def test_citation_accuracy_matches_any_chunk_of_the_paper():
    assert citation_accuracy(["a#3"], "a")
    assert not citation_accuracy(["b#0"], "a")
    assert doc_id_of("2401.00001v1#4") == "2401.00001v1"


def test_question_dataclass_is_frozen():
    question = Question(qid="q1", question="?", gold_doc_id="a", expected_answer="x")
    with pytest.raises(FrozenInstanceError):
        question.qid = "q2"
