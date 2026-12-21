import pytest

from rag_eval_lab.rerank import CrossEncoderReranker


@pytest.mark.model
def test_reranker_puts_the_relevant_passage_first():
    reranker = CrossEncoderReranker()
    candidates = [
        ("a#0", "The history of the printing press in early modern Europe."),
        ("b#0", "Cross-encoder reranking scores a question and a passage together."),
    ]
    assert reranker.rerank("what does a cross-encoder do", candidates, limit=1) == ["b#0"]


def test_reranker_with_no_candidates():
    assert CrossEncoderReranker().rerank("anything", [], limit=3) == []
