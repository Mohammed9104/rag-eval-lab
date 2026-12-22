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
def test_every_citation_points_at_a_retrieved_passage():
    """A citation the service cannot show is worse than no citation."""
    service = RagService()
    result = service.ask("What does a cross-encoder do that a bi-encoder cannot?")
    retrieved = {passage["chunk_id"] for passage in result["passages"]}
    for citation in result["citations"]:
        assert citation["chunk_id"] in retrieved
