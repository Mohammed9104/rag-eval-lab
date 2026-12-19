"""Guards on the eval set itself: a broken question is worse than a weak score."""

from pathlib import Path

import pytest

from rag_eval_lab.corpus import load_corpus
from rag_eval_lab.evaluation import load_questions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def docs():
    return {doc.doc_id: doc for doc in load_corpus(ROOT / "data" / "corpus.jsonl")}


@pytest.fixture(scope="module")
def questions():
    return load_questions(ROOT / "data" / "eval" / "questions.jsonl")


def test_question_ids_are_unique(questions):
    ids = [question.qid for question in questions]
    assert len(ids) == len(set(ids))


def test_every_question_points_at_a_real_document(questions, docs):
    missing = [question.qid for question in questions if question.gold_doc_id not in docs]
    assert not missing


def test_every_expected_answer_appears_in_its_gold_document(questions, docs):
    """An answer string that is not in the source cannot be graded fairly."""
    problems = []
    for question in questions:
        doc = docs[question.gold_doc_id]
        haystack = f"{doc.title} {doc.abstract}".lower()
        if question.expected_answer.lower() not in haystack:
            problems.append((question.qid, question.expected_answer))
    assert not problems


def test_eval_set_is_not_tiny(questions):
    assert len(questions) >= 40
