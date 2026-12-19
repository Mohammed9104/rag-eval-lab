"""Corpus loading and chunking.

The corpus is a jsonl file with one document per line:
{"doc_id": "...", "title": "...", "abstract": "...", "url": "..."}

Chunks keep a pointer back to their document so retrieval results can be
reported per passage while answers can still cite the paper.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    abstract: str
    url: str = ""

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    position: int


def load_corpus(path: str | Path) -> list[Document]:
    """Read a jsonl corpus file. Blank lines are skipped."""
    docs: list[Document] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = {"doc_id", "title", "abstract"} - row.keys()
            if missing:
                raise ValueError(f"line {line_no}: missing fields {sorted(missing)}")
            docs.append(
                Document(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    abstract=row["abstract"],
                    url=row.get("url", ""),
                )
            )
    if not docs:
        raise ValueError(f"corpus at {path} is empty")
    return docs


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 30) -> list[str]:
    """Split text into sentence-aligned chunks of at most `max_words` words.

    Consecutive chunks share trailing sentences worth up to `overlap_words`
    words so an answer that straddles a boundary is still retrievable. A single
    sentence longer than `max_words` is kept whole rather than cut mid-sentence.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be in [0, max_words)")

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current))
            carry: list[str] = []
            carry_words = 0
            for previous in reversed(current):
                previous_words = len(previous.split())
                if carry_words + previous_words > overlap_words:
                    break
                carry.insert(0, previous)
                carry_words += previous_words
            current = carry
            current_words = carry_words
        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(
    docs: list[Document], max_words: int = 120, overlap_words: int = 30
) -> list[Chunk]:
    """Chunk every document, giving each chunk a stable id `<doc_id>#<position>`."""
    chunks: list[Chunk] = []
    for doc in docs:
        for position, text in enumerate(chunk_text(doc.abstract, max_words, overlap_words)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{position}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=text,
                    position=position,
                )
            )
    return chunks
