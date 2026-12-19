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

## The eval set

60 questions over the 194-document corpus, in two tiers:

- **precise** (40): a fact-seeking question that names the thing it is about.
  This is the easy tier. A lexical baseline can win it, and saying so is the
  point: a benchmark nobody fails measures nothing.
- **paraphrase** (20): the same kind of request written the way a person would
  write it, without the paper's own vocabulary. This is the tier where
  retrieval methods separate.

Every question is checked by a test: the gold document must exist and the
expected answer string must appear in it, so a question cannot silently grade
against something the corpus does not say.

## Results

Measured with `python scripts/run_eval.py`, k=5, 491 chunks. Nothing estimated.

| Run | tier | hit@1 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | all | 0.917 | 0.967 | 0.936 |
| BM25 | precise | 1.000 | 1.000 | 1.000 |
| BM25 | paraphrase | 0.750 | 0.900 | 0.808 |
| dense (bge-small) | all | 0.917 | 1.000 | 0.956 |
| dense (bge-small) | precise | 0.925 | 1.000 | 0.963 |
| dense (bge-small) | paraphrase | 0.900 | 1.000 | 0.942 |

BM25 saturates the precise tier, as expected for questions that reuse the
paper's own words. The paraphrase tier is the interesting one: 0.750 hit@1
leaves real room, and the misses (q41, q46) are the cases where the question
and the document share almost no vocabulary.

Dense retrieval flips the picture. On the paraphrase tier it lifts hit@1 from
0.750 to 0.900 and MRR from 0.808 to 0.942, and it finds the gold passage in
the top 5 for every question. On the precise tier it drops from 1.000 to 0.925:
exact term matching still wins when the question quotes the paper.

Neither retriever wins both tiers, which is the case for combining them. That
is the next stage, and it has to be judged on both tiers at once rather than on
one average that hides the trade.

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
- [x] Corpus ingestion and chunking
- [x] Eval set and BM25 baseline with numbers
- [x] Dense retrieval and comparison
- [ ] Grounded generation with citations
- [ ] Hybrid retrieval, reranking, demo UI
- [ ] Deployed demo and v0.1
