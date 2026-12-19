"""Build data/corpus.jsonl from the public arXiv API.

Run once; the output is committed so the eval never depends on the network or
on arXiv being up. Requests are spaced to respect arXiv's rate limit.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
TARGET_DOCS = 200
PAGE_SIZE = 100
CATEGORIES = ("cs.CL", "cs.IR")


def fetch_page(category: str, start: int, size: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    request = urllib.request.Request(
        f"{API}?{query}", headers={"User-Agent": "rag-eval-lab/0.1 (corpus build)"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    docs = []
    for entry in root.findall(f"{ATOM}entry"):
        title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        abstract = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
        raw_id = (entry.findtext(f"{ATOM}id") or "").strip()
        if not title or len(abstract.split()) < 40:
            continue
        doc_id = raw_id.rsplit("/", 1)[-1]
        docs.append({"doc_id": doc_id, "title": title, "abstract": abstract, "url": raw_id})
    return docs


def main() -> int:
    out = Path("data/corpus.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    collected: dict[str, dict] = {}
    per_category = TARGET_DOCS // len(CATEGORIES)

    for category in CATEGORIES:
        for page in range(3):
            start = page * PAGE_SIZE
            if start >= per_category:
                break
            size = min(PAGE_SIZE, per_category - start)
            print(f"fetching {category} {start}..{start + size}", file=sys.stderr)
            for doc in fetch_page(category, start, size):
                collected.setdefault(doc["doc_id"], doc)
            time.sleep(3)

    docs = sorted(collected.values(), key=lambda doc: doc["doc_id"])[:TARGET_DOCS]
    if len(docs) < TARGET_DOCS * 0.8:
        raise SystemExit(f"only collected {len(docs)} documents, refusing to write a thin corpus")

    with out.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"wrote {len(docs)} documents to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
