FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CLUSTERBENCH_DATASET_DIR=/app/outputs/demo_run \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY clusterbench/ ./clusterbench/
COPY outputs/demo_run/ ./outputs/demo_run/

RUN pip install --no-cache-dir ".[web]"

EXPOSE 8080

CMD ["sh", "-c", "uvicorn clusterbench.web:app --host 0.0.0.0 --port ${PORT:-8080}"]
