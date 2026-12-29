# Build context: repository root (see docker-compose.yml)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PROJECT_ROOT=/srv PYTHONPATH=/srv:/srv/ml_pipeline
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv

COPY apps/api/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# application code + model artifacts + knowledge sources (no secrets: .env is injected at runtime)
COPY apps/api/app ./app
COPY apps/api/tests ./tests
COPY ml_pipeline/beps_features.py ./ml_pipeline/beps_features.py
COPY ml_pipeline/artifacts ./ml_pipeline/artifacts
COPY knowledge_base/__init__.py knowledge_base/ingest.py knowledge_base/evaluate_rag.py ./knowledge_base/
COPY data/docs ./data/docs

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /srv
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD curl -fs http://127.0.0.1:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
