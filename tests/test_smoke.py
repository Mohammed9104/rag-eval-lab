import rag_eval_lab


def test_version_is_a_string():
    assert isinstance(rag_eval_lab.__version__, str)
    assert rag_eval_lab.__version__.count(".") >= 1
