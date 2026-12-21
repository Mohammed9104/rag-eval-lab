"""Hybrid retrieval: fuse a lexical ranking and a dense ranking.

Reciprocal rank fusion is used instead of score normalisation because BM25
scores and cosine similarities live on different scales and neither is
calibrated. RRF only looks at rank position, so it needs no tuning and no
per-corpus constants.
"""

from __future__ import annotations

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], limit: int = 5, k: int = RRF_K
) -> list[str]:
    """Fuse ranked chunk-id lists into one, by 1/(k + rank) summed over lists."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [chunk_id for chunk_id, _ in ordered[:limit]]
