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

80 questions over the 194-document corpus, in three tiers:

- **precise** (40): a fact-seeking question that names the thing it is about.
  The easy tier. A lexical baseline can win it, and saying so is the point: a
  benchmark nobody fails measures nothing.
- **paraphrase** (20): the same kind of request written the way a person would
  write it, without the paper's own vocabulary. This is where retrieval methods
  separate.
- **twin** (20): questions about papers that have a near-duplicate sibling in the
  corpus. The pairs were found by nearest-neighbour search over the embeddings,
  not picked by hand, and every one sits at 0.86-0.93 cosine similarity: two
  papers on generative recommendation with semantic IDs, two independent
  evaluations of the same Turkish model family, two rerankers built on the same
  decision model. Retrieval has to tell siblings apart, not just find the topic.

Every question is checked by a test: the gold document must exist and the
expected answer string must appear in it, so a question cannot silently grade
against something the corpus does not say.

## Results

Two levels are reported, because they answer different questions:

- **document**: was the right paper in the top k? Forgiving: any passage of that
  paper counts.
- **passage**: was the specific passage that contains the answer in the top k?
  This is the number that matters, because it is what gets cited.

k=5, 491 chunks, 80 questions. Measured with `python scripts/run_eval.py`.

| Run | tier | hit@1 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | all | 0.938 | 0.975 | 0.952 |
| BM25 | precise | 1.000 | 1.000 | 1.000 |
| BM25 | paraphrase | 0.750 | 0.900 | 0.808 |
| BM25 | twin | 1.000 | 1.000 | 1.000 |
| dense (bge-small) | all | 0.912 | 1.000 | 0.948 |
| dense (bge-small) | precise | 0.925 | 1.000 | 0.963 |
| dense (bge-small) | paraphrase | 0.900 | 1.000 | 0.942 |
| dense (bge-small) | twin | 0.900 | 1.000 | 0.927 |
| hybrid (RRF) | all | 0.988 | 1.000 | 0.992 |
| hybrid (RRF) | precise | 1.000 | 1.000 | 1.000 |
| hybrid (RRF) | paraphrase | 1.000 | 1.000 | 1.000 |
| hybrid (RRF) | twin | 0.950 | 1.000 | 0.967 |
| hybrid + rerank | all | 0.975 | 0.988 | 0.981 |
| hybrid + rerank | precise | 1.000 | 1.000 | 1.000 |
| hybrid + rerank | paraphrase | 0.900 | 0.950 | 0.925 |
| hybrid + rerank | twin | 1.000 | 1.000 | 1.000 |

Passage level:

| Run | tier | hit@1 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | all | 0.875 | 0.925 | 0.895 |
| BM25 | paraphrase | 0.650 | 0.800 | 0.704 |
| BM25 | twin | 1.000 | 1.000 | 1.000 |
| dense (bge-small) | all | 0.750 | 0.950 | 0.830 |
| dense (bge-small) | paraphrase | 0.700 | 0.950 | 0.796 |
| dense (bge-small) | twin | 0.800 | 1.000 | 0.864 |
| hybrid (RRF) | all | 0.863 | 0.950 | 0.900 |
| hybrid (RRF) | paraphrase | 0.800 | 0.900 | 0.850 |
| hybrid (RRF) | twin | 0.900 | 1.000 | 0.942 |
| hybrid + rerank | all | 0.925 | 0.950 | 0.938 |
| hybrid + rerank | paraphrase | 0.800 | 0.900 | 0.850 |
| hybrid + rerank | twin | 1.000 | 1.000 | 1.000 |

What the numbers say, in the order they convinced me:

**BM25 and dense fail in opposite places.** BM25 saturates the precise tier and
drops to 0.750 on paraphrase; dense does the reverse, 0.900 on paraphrase and
0.925 on precise. Each one wins the tier the other loses.

**Fusion fixes both.** Reciprocal rank fusion of the two rankings reaches 1.000
on precise and paraphrase. RRF is used instead of score normalisation because
BM25 scores and cosine similarities are on different scales and neither is
calibrated; RRF only reads rank position, so it needs no tuning.

**Near-duplicates punish the embeddings, not the keywords.** On the twin tier
BM25 is perfect, 1.000 at both levels, while dense drops to 0.900 documents and
0.800 passages: two papers about the same idea land almost on top of each other
in vector space. Fusion splits the difference and lands at 0.950, worse than
BM25 alone on that tier. This is the finding that stopped me assuming hybrid is
strictly better than both of its parts.

**Reranking earns its place here.** Once the eval had twins in it, the
cross-encoder lifted passage hit@1 from 0.863 to 0.925 and fixed the twin tier
outright, at a cost of 1.3 points of document hit@1 (0.988 to 0.975). On the
earlier, easier set it looked like a wash, which is why the harder tier came
before more features: a benchmark everything saturates cannot tell you what to
build next.

**Document hit@1 hides the real difference.** At passage level hybrid is 0.863
against BM25's 0.875 and dense's 0.750. The document metric made dense look
close to BM25 when it was 12 points worse at finding the passage that holds the
answer.

Reranking is also the slowest stage: the reranked run takes about 80 seconds on
two CPU cores, against three seconds for the first-stage runs.

## Answers, not just retrieval

Retrieval scores say whether the right paper was found. They say nothing about
whether the answer used it. `scripts/run_answer_eval.py` scores the whole
pipeline: the generator receives the top-k passages, must answer only from them
and cite a passage id in square brackets, and each citation is checked against
the gold document.

| Run | tier | citation_accuracy | answer_contains |
| --- | --- | --- | --- |
| hybrid + extractive | all | 0.988 | 0.725 |
| hybrid + extractive | paraphrase | 1.000 | 0.650 |
| hybrid + extractive | precise | 1.000 | 0.750 |
| hybrid + extractive | twin | 0.950 | 0.750 |
| BM25 + extractive | all | 0.938 | 0.750 |
| BM25 + extractive | paraphrase | 0.750 | 0.550 |
| BM25 + extractive | precise | 1.000 | 0.800 |
| BM25 + extractive | twin | 1.000 | 0.850 |
| dense + extractive | all | 0.912 | 0.637 |
| dense + extractive | paraphrase | 0.900 | 0.600 |
| dense + extractive | precise | 0.925 | 0.650 |
| dense + extractive | twin | 0.900 | 0.650 |

The extractive generator is the floor, and it is deliberately dumb: it answers
with the best-matching sentence of the **top-ranked** passage and cites it. It
does not re-rank the passages, so citation accuracy equals document hit@1 by
construction: with hybrid retrieval it cites the right paper every time, and
with dense retrieval it inherits dense's 0.917.

The weaker number is answer coverage: 0.725 even with near-perfect citations,
because a source sentence rarely contains the exact expected answer string. That
gap is what a model has to earn, and now there is a number to hold it to.

Two things I tried and kept out, because the eval said no: ranking sentences by
overlap density rather than raw overlap (reads better, scored worse: 0.683
against 0.717), and letting the baseline return several sentences without a
length cap (longer answers win on `answer_contains` by accident, which is a
metric artefact worth knowing about rather than exploiting).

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

## Demo

```bash
pip install -e ".[demo]"
uvicorn app:app --reload      # http://127.0.0.1:8000
```

One page, one endpoint. The index is built at startup, so the first request
after boot is the slow one, and each answer takes about a second because it is
reranked. Every answer shows the passages it cited, with links to the papers.
The demo runs on the extractive baseline, so it quotes a source sentence rather
than composing an answer; it says "not in the corpus" only when nothing in the
retrieved passages shares a term with the question, which is a weaker guarantee
than a model would give.

## Deploy

The repo ships a `Dockerfile` and a root `render.yaml`, so the demo is one
click on Render's free plan:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Mohammed9104/rag-eval-lab)

That opens Render with this repo selected: sign in with GitHub, review the one
service, click Deploy Blueprint. Nothing to configure. The embedding cache is
built during the image build rather than at boot, so a cold start does not pay
for it. The free instance sleeps when idle, so the first request after a quiet
spell takes a few seconds.

It is not deployed yet: every free host wants an account, and this one is mine
to hand over, not to create.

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

## What I would do next

- **A model generator run with numbers.** The Gemini and Ollama providers are
  written and share the extractive path's prompt; what is missing is a key and
  therefore a row in the answers table. Until then the table measures a
  baseline, and says so.
- **Faithfulness with a judge.** Citation accuracy says the cited paper is the
  right one. It does not say the answer is supported by the passage it cites.
  That needs a judge model and a prompt worth trusting, which is a small project
  of its own.
- **A multi-hop tier.** The twin tier broke the saturation, but every question
  still needs one paper. Questions that need two documents chained together
  would test the retriever and the generator differently, and the eval schema
  currently assumes a single gold document.
- **Cost and latency per answer.** Seconds and tokens per question, next to the
  quality numbers, because a 2% quality gain that doubles latency is not a gain.

## Roadmap

- [x] Scaffold, CI, packaging
- [x] Corpus ingestion and chunking
- [x] Eval set and BM25 baseline with numbers
- [x] Dense retrieval and comparison
- [x] Grounded generation with citations (extractive baseline; model runs pending a key)
- [x] Hybrid retrieval and reranking
- [x] Demo app (`uvicorn app:app`, one page, one endpoint)
- [ ] Deployed demo (one-click Render blueprint ready, not yet deployed)
- [x] v0.1 tag
