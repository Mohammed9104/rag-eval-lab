from rag_eval_lab.bm25 import BM25Index, tokenize


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The Retrieval of a Passage") == ["retrieval", "passage"]


def test_bm25_ranks_the_matching_document_first():
    index = BM25Index()
    index.add("d1", "dense retrieval with reranking")
    index.add("d2", "a study of protein folding")
    index.add("d3", "sparse retrieval baselines")
    assert index.search("retrieval", k=2)[0][0] in {"d1", "d3"}
    assert index.search("protein", k=1)[0][0] == "d2"


def test_bm25_returns_nothing_for_unseen_terms():
    index = BM25Index()
    index.add("d1", "retrieval")
    assert index.search("zzzz", k=5) == []


def test_bm25_empty_index_is_safe():
    assert BM25Index().search("anything") == []
