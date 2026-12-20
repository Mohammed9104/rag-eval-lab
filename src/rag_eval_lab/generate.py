"""Answer generation over retrieved passages, with citations.

Three providers behind one interface so the eval scores the whole pipeline:

- `extractive` needs no model and no key. It answers with the sentence from the
  retrieved passages that best matches the question, and cites the passage it
  took it from. It is the floor: any model has to beat this on the same
  questions before its cost is worth anything.
- `gemini` and `ollama` build the same prompt and differ only in transport.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from rag_eval_lab.bm25 import STOPWORDS

CITATION = re.compile(r"\[([A-Za-z0-9._#\-]+)\]")
NOT_FOUND = "not in the corpus"


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    cited_chunk_ids: list[str]
    provider: str


class Generator(Protocol):
    name: str

    def answer(self, question: str, passages: list[Passage]) -> Answer: ...


def build_prompt(question: str, passages: list[Passage]) -> str:
    blocks = "\n\n".join(
        f"[{passage.chunk_id}] {passage.title}\n{passage.text}" for passage in passages
    )
    return (
        "Answer the question using only the passages below.\n"
        "Cite every claim with the passage id in square brackets, like [2401.00001v1#0].\n"
        f'If the passages do not contain the answer, reply exactly "{NOT_FOUND}".\n'
        "Keep the answer to two sentences.\n\n"
        f"Passages:\n{blocks}\n\nQuestion: {question}\nAnswer:"
    )


def parse_citations(text: str, passages: list[Passage]) -> list[str]:
    """Keep only ids that name a passage we actually supplied."""
    supplied = {passage.chunk_id for passage in passages}
    seen: list[str] = []
    for match in CITATION.findall(text):
        if match in supplied and match not in seen:
            seen.append(match)
    return seen


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if len(word) > 2 and word not in STOPWORDS}


def extractive_answer(question: str, passages: list[Passage], max_sentences: int = 2) -> Answer:
    """Pick the sentences that best match the question and cite their passage."""
    if not passages:
        return Answer(text=NOT_FOUND, cited_chunk_ids=[], provider="extractive")

    question_words = _content_words(question)
    best: tuple[int, int, str, str] | None = None  # (score, rank, sentence, chunk_id)
    for rank, passage in enumerate(passages):
        sentences = re.split(r"(?<=[.!?])\s+", passage.text)
        for sentence in sentences:
            overlap = len(question_words & _content_words(sentence))
            if overlap and (best is None or (overlap, -rank) > (best[0], -best[1])):
                best = (overlap, rank, sentence.strip(), passage.chunk_id)

    if best is None:
        return Answer(text=NOT_FOUND, cited_chunk_ids=[], provider="extractive")

    score, rank, sentence, chunk_id = best
    passage = passages[rank]
    answer_sentences = [sentence]
    if max_sentences > 1:
        for candidate in re.split(r"(?<=[.!?])\s+", passage.text):
            candidate = candidate.strip()
            if candidate == sentence or not candidate:
                continue
            if len(question_words & _content_words(candidate)) >= max(2, score // 2):
                answer_sentences.append(candidate)
            if len(answer_sentences) >= max_sentences:
                break
    text = " ".join(answer_sentences) + f" [{chunk_id}]"
    return Answer(text=text, cited_chunk_ids=[chunk_id], provider="extractive")


def _post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


class GeminiGenerator:
    """Google Gemini via the REST API. Needs GEMINI_API_KEY in the environment."""

    name = "gemini"

    def __init__(self, model: str = "gemini-2.0-flash", api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

    def answer(self, question: str, passages: list[Passage]) -> Answer:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": build_prompt(question, passages)}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 256},
        }
        response = _post_json(url, payload)
        try:
            text = response["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as error:
            raise RuntimeError(f"unexpected Gemini response: {response}") from error
        return Answer(
            text=text,
            cited_chunk_ids=parse_citations(text, passages),
            provider=self.name,
        )


class OllamaGenerator:
    """Local model through Ollama, for a run with no API key and no network."""

    name = "ollama"

    def __init__(self, model: str = "llama3.2", base_url: str | None = None):
        self.model = model
        self.base_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    def answer(self, question: str, passages: list[Passage]) -> Answer:
        payload = {
            "model": self.model,
            "prompt": build_prompt(question, passages),
            "stream": False,
            "options": {"temperature": 0},
        }
        response = _post_json(f"{self.base_url}/api/generate", payload)
        text = (response.get("response") or "").strip()
        return Answer(
            text=text or NOT_FOUND,
            cited_chunk_ids=parse_citations(text, passages),
            provider=self.name,
        )


def get_generator(name: str) -> Generator:
    if name == "extractive":
        return _ExtractiveGenerator()
    if name == "gemini":
        return GeminiGenerator()
    if name == "ollama":
        return OllamaGenerator()
    raise ValueError(f"unknown generator: {name}")


class _ExtractiveGenerator:
    name = "extractive"

    def answer(self, question: str, passages: list[Passage]) -> Answer:
        return extractive_answer(question, passages)
