# rag-eval-lab

A retrieval-augmented answering system over 194 arXiv abstracts, with an
evaluation harness that measures it.

The answering part is deliberately small. What this repo is about is
measurement: every retrieval or generation change here is kept or rejected by
the eval set, not by whether one demo answer looked good.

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

## Answers, not just retrieval

Retrieval scores say whether the right paper was found. They say nothing about
whether the answer used it. `scripts/run_answer_eval.py` scores the whole
pipeline: the generator receives the top-k passages, must answer only from them
and cite a passage id in square brackets, and each citation is checked against
the gold document.

| Run | tier | citation_accuracy | answer_contains |
| --- | --- | --- | --- |
| dense + extractive | all | 0.983 | 0.683 |
| dense + extractive | paraphrase | 0.950 | 0.500 |
| dense + extractive | precise | 1.000 | 0.775 |
| BM25 + extractive | all | 0.883 | 0.633 |
| BM25 + extractive | paraphrase | 0.650 | 0.300 |
| BM25 + extractive | precise | 1.000 | 0.800 |

The extractive generator is the floor, and it is deliberately dumb: it answers
with the retrieved sentence that best matches the question and cites the
passage it came from. It cites the right paper 98.3% of the time, but it
reproduces the expected answer string only 68.3% of the time, because it hands
back a source sentence instead of composing an answer. That gap is exactly what
a model has to earn, and now there is a number to hold it to.

Two model providers ship behind the same prompt, `gemini` and `ollama`,
selected with `--generator`. The table above is the key-free baseline; the
model rows get added with the same script and the same questions.

`faithfulness` is not measured yet: it needs a judge model and a prompt, and
reporting it before it exists would be worse than leaving it out.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/fetch_corpus.py          # rebuild data/corpus.jsonl (already committed)
pytest -q
```

## Layout

```
src/rag_eval_lab/   library code (corpus, retrieval, generation, eval)
scripts/            one-off and CLI entry points
data/corpus.jsonl   the fixed corpus the eval runs against
tests/              unit tests
```

## Design decisions

**Sentence-aligned chunks with overlap.** Fixed token windows cut answers in
half and make retrieval look worse than the retriever is. Chunks break on
sentence boundaries, carry the trailing sentences of the previous chunk, and a
single sentence longer than the limit stays whole instead of being sliced.

**BM25 written here instead of imported.** About sixty lines and no dependency,
so I can point at the scoring function when someone asks what the baseline
actually is. It also sets an honest floor: a dense model that cannot beat it is
not earning its download.

**Two eval tiers, reported separately.** Questions that quote the paper are
easy and a lexical search wins them outright. Questions written the way a person
asks, without the paper's vocabulary, are where methods separate. Reporting both
tiers shows the trade; one averaged number would hide it.

**A test on the eval set itself.** `tests/test_eval_dataset.py` fails if a
question points at a document that does not exist or if its expected answer does
not appear in the gold document. A wrong label would quietly corrupt every
number in the results table, and nothing else would catch it.

**A fixed, committed corpus.** The eval runs offline, scores the same on any
machine, and swapping the corpus becomes a deliberate change with a fresh run
instead of silent drift.

**ONNX embeddings instead of torch.** fastembed keeps install size and memory
small: the full eval builds its index and runs in under a minute on a 1 GB CPU
box with no GPU.

## Why a fixed corpus

The corpus is committed so the eval is reproducible and cheap: no network at
test time, no moving target, and the same questions score the same way on any
machine. Swapping the corpus is a deliberate change with a new eval run.

## Roadmap

- [x] Scaffold, CI, packaging
- [x] Corpus ingestion and chunking
- [x] Eval set and BM25 baseline with numbers
- [x] Dense retrieval and comparison
- [x] Grounded generation with citations (extractive baseline; model runs pending a key)
- [ ] Hybrid retrieval, reranking, demo UI
- [ ] Deployed demo and v0.1
