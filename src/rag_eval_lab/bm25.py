"""A small, dependency-free Okapi BM25 index.

Kept in the repo rather than pulled in so the scoring is inspectable and the
baseline is exactly what the README claims it is.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has",
        "have", "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the",
        "their", "them", "then", "there", "these", "this", "to", "was", "were", "what",
        "when", "where", "which", "who", "why", "will", "with", "we", "our", "us",
    ]
)


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOPWORDS]


@dataclass
class BM25Index:
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.doc_ids: list[str] = []
        self.doc_tokens: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.doc_freq: Counter[str] = Counter()
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self.avg_len: float = 0.0

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        counts = Counter(tokens)
        index = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_tokens.append(counts)
        self.doc_len.append(len(tokens))
        for term, tf in counts.items():
            self.doc_freq[term] += 1
            self._postings.setdefault(term, []).append((index, tf))
        self.avg_len = sum(self.doc_len) / len(self.doc_len)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        total = len(self.doc_ids)
        scores: dict[int, float] = {}
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (total - self.doc_freq[term] + 0.5) / (self.doc_freq[term] + 0.5))
            for index, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[index] / self.avg_len)
                scores[index] = scores.get(index, 0.0) + idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.doc_ids[index], score) for index, score in ranked]
