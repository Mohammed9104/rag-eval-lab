import pytest

from rag_eval_lab.service import RagService


@pytest.mark.model
def test_service_answers_with_a_citation():
    service = RagService()
    result = service.ask("How many corruption types does the visual document benchmark apply?")
    assert result["answer"]
    assert result["citations"], "an answer must cite something"
    assert result["citations"][0]["url"].startswith("http")
    assert len(result["passages"]) == service.k


@pytest.mark.model
def test_service_is_honest_when_the_corpus_does_not_know():
    service = RagService()
    result = service.ask("What is the population of Peru?")
    assert result["answer"].lower().startswith("not in the corpus")
    assert result["citations"] == []
