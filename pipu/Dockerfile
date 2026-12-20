# Production Dockerfile for Pipu (FastAPI + LangGraph + SQLite + Hybrid RAG)
FROM python:3.12-slim

# Prevent Python from buffering logs and writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIPU_DB_PATH=/data/pipu_memory.db

WORKDIR /app/pipu

# 1. Copy & install dependencies FIRST so Docker caches packages across code edits!
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Create persistent data directory for SQLite and copy application code
RUN mkdir -p /data
COPY . .

# Hugging Face Spaces uses 7860; Render/Railway inject $PORT (defaults to 8000)
EXPOSE 8000

CMD ["sh", "-c", "uvicorn pipu.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
