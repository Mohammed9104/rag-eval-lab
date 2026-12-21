FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY app.py ./
COPY data ./data
COPY scripts ./scripts

RUN pip install --upgrade pip && pip install -e ".[demo]"

# Build the embedding cache at image build time so a cold start does not pay for
# it and the running container stays inside a small memory budget.
RUN python scripts/run_eval.py --retriever dense --k 5 > /dev/null

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
