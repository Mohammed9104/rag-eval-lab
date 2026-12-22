"""A single entry point for the demo and for anyone importing the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from rag_eval_lab.bm25 import BM25Index
from rag_eval_lab.corpus import Chunk, build_chunks, load_corpus
from rag_eval_lab.dense import DenseIndex
from rag_eval_lab.generate import Answer, Passage, get_generator
from rag_eval_lab.hybrid import reciprocal_rank_fusion
from rag_eval_lab.rerank import CrossEncoderReranker


@dataclass
class RagService:
    corpus_path: str = "data/corpus.jsonl"
    generator: str = "extractive"
    k: int = 5
    rerank: bool = True

    def __post_init__(self) -> None:
        docs = load_corpus(self.corpus_path)
        self.chunks: list[Chunk] = build_chunks(docs)
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.url_by_doc = {doc.doc_id: doc.url for doc in docs}
        self.lexical = BM25Index()
        for chunk in self.chunks:
            self.lexical.add(chunk.chunk_id, f"{chunk.title}. {chunk.text}")
        self.dense = DenseIndex()
        self.dense.build(
            [chunk.chunk_id for chunk in self.chunks],
            [f"{chunk.title}. {chunk.text}" for chunk in self.chunks],
        )
        self.reranker = CrossEncoderReranker() if self.rerank else None
        self.generator_impl = get_generator(self.generator)

    def retrieve(self, question: str) -> list[Passage]:
        shortlist = max(self.k * 4, 20)
        lexical = [chunk_id for chunk_id, _ in self.lexical.search(question, k=shortlist)]
        semantic = [chunk_id for chunk_id, _ in self.dense.search(question, k=shortlist)]
        fused = reciprocal_rank_fusion([lexical, semantic], limit=max(self.k * 4, 20))
        if self.reranker is not None:
            candidates = [
                (chunk_id, f"{self.by_id[chunk_id].title}. {self.by_id[chunk_id].text}")
                for chunk_id in fused
                if chunk_id in self.by_id
            ]
            fused = self.reranker.rerank(question, candidates, limit=self.k)
        return [
            Passage(chunk_id=chunk_id, title=self.by_id[chunk_id].title, text=self.by_id[chunk_id].text)
            for chunk_id in fused
            if chunk_id in self.by_id
        ]

    def ask(self, question: str) -> dict:
        passages = self.retrieve(question)
        answer: Answer = self.generator_impl.answer(question, passages)
        citations = []
        for chunk_id in answer.cited_chunk_ids:
            chunk = self.by_id.get(chunk_id)
            if chunk is None:
                continue
            citations.append(
                {
                    "chunk_id": chunk_id,
                    "title": chunk.title,
                    "url": self.url_by_doc.get(chunk.doc_id, ""),
                }
            )
        return {
            "question": question,
            "answer": answer.text,
            "citations": citations,
            "passages": [
                {"chunk_id": passage.chunk_id, "title": passage.title, "text": passage.text}
                for passage in passages
            ],
        }
