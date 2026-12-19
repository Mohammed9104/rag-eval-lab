# rag-eval-lab

A small retrieval-augmented answering system with an evaluation harness that
actually measures it. The point is not the chatbot: it is the numbers, how they
were produced, and the decisions they justify.

Every retrieval or generation change in this repo is kept or rejected by the
eval set, not by how good a demo answer looked once.

## What it measures

| Metric | What it answers |
| --- | --- |
| `hit@k` | Did the passage that contains the answer appear in the top k? |
| `MRR` | How high did the first correct passage rank? |
| `citation_accuracy` | Did the answer cite a passage that actually supports it? |
| `faithfulness` | Is every claim in the answer backed by the cited passage? |
| `answer_contains` | Does the answer contain the expected short answer string? |

Retrieval metrics are computed automatically. `faithfulness` needs a judge
model, so it is reported separately and the judge prompt ships with the repo.

## Results

Filled in as each stage lands. Nothing here is estimated.

| Run | hit@1 | hit@5 | MRR | citation_acc | faithfulness | answer_contains |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 baseline | TBD | TBD | TBD | - | - | - |
| Dense (bge-small) | TBD | TBD | TBD | - | - | - |
| Hybrid + rerank | TBD | TBD | TBD | TBD | TBD | TBD |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/fetch_corpus.py          # build data/corpus.jsonl (200 arXiv abstracts)
pytest -q
```

## Layout

```
src/rag_eval_lab/   library code (corpus, retrieval, generation, eval)
scripts/            one-off and CLI entry points
data/corpus.jsonl   the fixed corpus the eval runs against
tests/              unit tests
```

## Why a fixed corpus

The corpus is committed so the eval is reproducible and cheap: no network at
test time, no moving target, and the same questions score the same way on any
machine. Swapping the corpus is a deliberate change with a new eval run.

## Roadmap

- [x] Scaffold, CI, packaging
- [ ] Corpus ingestion and chunking
- [ ] Eval set and BM25 baseline with numbers
- [ ] Dense retrieval and comparison
- [ ] Grounded generation with citations
- [ ] Hybrid retrieval, reranking, demo UI
- [ ] Deployed demo and v0.1
