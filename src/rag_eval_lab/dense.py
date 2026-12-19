"""Dense retrieval over ONNX embeddings.

fastembed keeps the install small and CPU-only: no torch, no GPU, and the same
model in CI as on a laptop. Embeddings are cached against a fingerprint of the
model name and the chunk ids, so re-running the eval does not re-embed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _fingerprint(model_name: str, chunk_ids: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    for chunk_id in chunk_ids:
        digest.update(chunk_id.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


class DenseIndex:
    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: str | Path = "indexes"):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.model = TextEmbedding(model_name=model_name, threads=1)
        self.chunk_ids: list[str] = []
        self.vectors: np.ndarray | None = None

    def _embed(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        """Embed in small batches: a single large batch spikes memory on CPU-only boxes."""
        out: list[np.ndarray] = []
        for start in range(0, len(texts), 64):
            window = texts[start : start + 64]
            out.extend(np.asarray(vector, dtype=np.float32) for vector in self.model.embed(window, batch_size=batch_size))
        vectors = np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-8, None)

    def build(self, chunk_ids: list[str], texts: list[str], use_cache: bool = True) -> None:
        self.chunk_ids = chunk_ids
        fingerprint = _fingerprint(self.model_name, chunk_ids)
        cache_file = self.cache_dir / f"dense-{fingerprint}.npy"
        if use_cache and cache_file.exists():
            vectors = np.load(cache_file)
            if vectors.shape[0] == len(chunk_ids):
                self.vectors = vectors
                return
        self.vectors = self._embed(texts)
        if use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self.vectors)
            (self.cache_dir / f"dense-{fingerprint}.json").write_text(
                json.dumps({"model": self.model_name, "chunks": len(chunk_ids)}), encoding="utf-8"
            )

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if self.vectors is None or not self.chunk_ids:
            return []
        query_vector = self._embed([query])[0]
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)[:k]
        return [(self.chunk_ids[index], float(scores[index])) for index in order]
