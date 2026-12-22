"""Minimal demo: one page, one endpoint.

    uvicorn app:app --reload
    # or: pip install -e ".[demo]" && uvicorn app:app

The index is built once at startup, so the first request after boot is the slow
one and the rest are instant.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag_eval_lab.service import RagService

app = FastAPI(title="rag-eval-lab")


@lru_cache(maxsize=1)
def service() -> RagService:
    return RagService()


class Question(BaseModel):
    question: str


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rag-eval-lab</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         max-width: 46rem; margin: 4rem auto; padding: 0 1.25rem; }
  h1 { font-size: 1.4rem; margin-bottom: .25rem; }
  p.sub { margin-top: 0; opacity: .7; }
  form { display: flex; gap: .5rem; margin: 1.5rem 0; }
  input[type=text] { flex: 1; padding: .65rem .8rem; font-size: 1rem;
                     border: 1px solid #8884; border-radius: 8px; background: transparent; color: inherit; }
  button { padding: .65rem 1rem; font-size: 1rem; border-radius: 8px; border: 0;
           background: #2b6cb0; color: white; cursor: pointer; }
  #answer { white-space: pre-wrap; padding: 1rem; border-radius: 8px; background: #8881; min-height: 2rem; }
  ol { padding-left: 1.2rem; }
  li { margin-bottom: .6rem; }
  .muted { opacity: .65; font-size: .9rem; }
</style>
</head>
<body>
  <h1>rag-eval-lab</h1>
  <p class="sub">Hybrid retrieval over 194 arXiv abstracts, with citations. The eval numbers are in the repo README.</p>
  <form id="f">
    <input type="text" id="q" placeholder="How do you keep a retriever from citing lookalike passages?" autofocus>
    <button type="submit">Ask</button>
  </form>
  <div id="answer" class="muted">Answers cite the passage they came from. The baseline behind this page is extractive: it quotes, it does not compose.</div>
  <div id="sources"></div>
<script>
const form = document.getElementById('f');
const out = document.getElementById('answer');
const sources = document.getElementById('sources');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = document.getElementById('q').value.trim();
  if (!question) return;
  out.className = 'muted';
  out.textContent = 'searching...';
  sources.innerHTML = '';
  const response = await fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question})
  });
  const data = await response.json();
  out.className = '';
  out.textContent = data.answer;
  if (data.citations.length) {
    sources.innerHTML = '<p class="muted">Sources</p><ol>' + data.citations.map(c =>
      `<li><a href="${c.url}" target="_blank" rel="noreferrer">${c.title}</a> <span class="muted">[${c.chunk_id}]</span></li>`
    ).join('') + '</ol>';
  }
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.post("/ask")
def ask(question: Question) -> dict:
    return service().ask(question.question)
