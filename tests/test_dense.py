import numpy as np
import pytest

from rag_eval_lab.dense import DenseIndex, _fingerprint


def test_fingerprint_changes_with_content():
    assert _fingerprint("m", ["a", "b"]) == _fingerprint("m", ["a", "b"])
    assert _fingerprint("m", ["a", "b"]) != _fingerprint("m", ["a", "c"])
    assert _fingerprint("m1", ["a"]) != _fingerprint("m2", ["a"])


@pytest.mark.model
def test_dense_index_ranks_the_matching_passage_first(tmp_path):
    index = DenseIndex(cache_dir=tmp_path)
    index.build(
        ["a#0", "b#0", "c#0"],
        [
            "Dense retrieval encodes queries and passages into a shared vector space.",
            "Protein folding prediction with contact maps.",
            "The history of the printing press in Europe.",
        ],
        use_cache=False,
    )
    assert index.search("how do vector search engines match a query to a passage", k=1)[0][0] == "a#0"
    assert index.search("when was the printing press invented", k=1)[0][0] == "c#0"


def test_empty_index_returns_nothing(tmp_path):
    index = DenseIndex(cache_dir=tmp_path)
    assert index.search("anything") == []
    assert np.allclose(np.zeros(1), np.zeros(1))
