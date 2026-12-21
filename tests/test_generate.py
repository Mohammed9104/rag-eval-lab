from rag_eval_lab.generate import (
    NOT_FOUND,
    Passage,
    build_prompt,
    extractive_answer,
    parse_citations,
)

PASSAGES = [
    Passage(
        chunk_id="d1#0",
        title="Dense retrieval",
        text="Dense retrieval encodes queries and passages as vectors. A reranker then reorders the top results.",
    ),
    Passage(
        chunk_id="d2#0",
        title="Protein folding",
        text="Contact maps predict which residues sit close in three dimensions.",
    ),
]


def test_prompt_carries_every_chunk_id():
    prompt = build_prompt("how does dense retrieval work?", PASSAGES)
    assert "[d1#0]" in prompt and "[d2#0]" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_parse_citations_keeps_only_supplied_ids():
    text = "Vectors are used [d1#0] and also [d9#3] and [d2#0]."
    assert parse_citations(text, PASSAGES) == ["d1#0", "d2#0"]


def test_parse_citations_deduplicates():
    assert parse_citations("[d1#0] again [d1#0]", PASSAGES) == ["d1#0"]


def test_extractive_answer_uses_the_top_ranked_passage():
    answer = extractive_answer("what does a reranker do to the top results?", PASSAGES)
    assert answer.cited_chunk_ids == ["d1#0"]
    assert "[d1#0]" in answer.text
    assert "reranker" in answer.text.lower()


def test_extractive_answer_defers_to_retriever_order():
    """A first passage that matches the question is cited, even if a later one matches better."""
    answer = extractive_answer("what do contact maps predict?", list(reversed(PASSAGES)))
    assert answer.cited_chunk_ids == ["d2#0"]


def test_extractive_answer_says_not_found_when_nothing_matches():
    answer = extractive_answer("what is the capital of Peru", PASSAGES)
    assert answer.text == NOT_FOUND
    assert answer.cited_chunk_ids == []


def test_extractive_answer_without_passages():
    assert extractive_answer("anything", []).text == NOT_FOUND
