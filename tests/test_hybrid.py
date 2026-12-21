from rag_eval_lab.hybrid import reciprocal_rank_fusion


def test_rrf_puts_a_result_ranked_first_by_both_lists_on_top():
    fused = reciprocal_rank_fusion([["a", "b"], ["a", "c"]], limit=3)
    assert fused[0] == "a"


def test_rrf_keeps_results_that_only_one_retriever_found():
    fused = reciprocal_rank_fusion([["a"], ["b"]], limit=2)
    assert set(fused) == {"a", "b"}


def test_rrf_respects_the_limit():
    fused = reciprocal_rank_fusion([["a", "b", "c", "d"]], limit=2)
    assert fused == ["a", "b"]


def test_rrf_with_no_lists_is_empty():
    assert reciprocal_rank_fusion([]) == []
