"""Cross-encoder reranking over the top of a first-stage ranking.

A cross-encoder reads the question and the passage together, which is slower
than comparing vectors and usually more accurate. It is therefore applied only
to a shortlist, never to the whole corpus.
"""

from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, threads: int = 1):
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name, threads=threads)

    def rerank(
        self, question: str, candidates: list[tuple[str, str]], limit: int = 5
    ) -> list[str]:
        if not candidates:
            return []
        scores = list(
            self.model.rerank(question, [text for _, text in candidates], batch_size=8)
        )
        order = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))
        return [candidates[index][0] for index in order[:limit]]
