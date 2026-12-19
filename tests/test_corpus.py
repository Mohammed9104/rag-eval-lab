import json

import pytest

from rag_eval_lab.corpus import (
    Document,
    build_chunks,
    chunk_text,
    load_corpus,
    split_sentences,
)


def test_split_sentences_keeps_terminators():
    assert split_sentences("One thing. Two things! Three?") == [
        "One thing.",
        "Two things!",
        "Three?",
    ]


def test_chunk_text_respects_max_words():
    text = " ".join(f"Sentence number {i} has a few words." for i in range(40))
    chunks = chunk_text(text, max_words=40, overlap_words=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.split()) <= 40


def test_chunk_text_overlaps_neighbours():
    text = " ".join(f"Token{i} sits here." for i in range(30))
    chunks = chunk_text(text, max_words=12, overlap_words=4)
    first_tail = chunks[0].split()[-2:]
    assert any(token in chunks[1] for token in first_tail)


def test_chunk_text_keeps_long_sentence_whole():
    sentence = " ".join(["word"] * 50) + "."
    assert chunk_text(sentence, max_words=10, overlap_words=2) == [sentence]


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c.", max_words=10, overlap_words=10)


def test_load_corpus_round_trip(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"doc_id": "2401.00001", "title": "A paper", "abstract": "An abstract.", "url": "u"},
        {"doc_id": "2401.00002", "title": "Another", "abstract": "Another abstract."},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    docs = load_corpus(path)
    assert [doc.doc_id for doc in docs] == ["2401.00001", "2401.00002"]
    assert docs[0].url == "u"
    assert docs[1].url == ""


def test_load_corpus_rejects_missing_fields(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"doc_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus(path)


def test_build_chunks_ids_are_stable_and_unique():
    docs = [Document(doc_id="d1", title="T", abstract="First sentence. Second sentence.")]
    chunks = build_chunks(docs)
    assert [chunk.chunk_id for chunk in chunks] == ["d1#0"]
    assert chunks[0].doc_id == "d1"
    assert chunks[0].title == "T"
