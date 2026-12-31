# PDF Document Intelligence: FastAPI backend + pipeline (Tesseract OCR included).
# Redis runs as a separate service (docker-compose.yml); Ollama runs on the host or its own container.
# Local development without Docker is unchanged: python -m src.main serve
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Tesseract binary + English data (PDFI_OCR_LANG defaults to "eng"); add tesseract-ocr-<lang> for other languages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Runtime dependencies only: everything in requirements.txt above the "# Development" section (pytest, httpx).
COPY requirements.txt ./
RUN sed '/^# Development/,$d' requirements.txt > /tmp/requirements-runtime.txt \
    && pip install -r /tmp/requirements-runtime.txt \
    && rm /tmp/requirements-runtime.txt

COPY src ./src

# Unprivileged user; data/ and logs/ are mount points for persistent volumes.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data /app/logs \
    && chown -R app:app /app/data /app/logs
USER app

EXPOSE 8010

# /api/health is open (no token) and checks Tesseract, Ollama and Redis.
HEALTHCHECK --interval=30s --timeout=15s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/api/health', timeout=10)" || exit 1

# Listening on 0.0.0.0 requires PDFI_API_AUTH_TOKEN: `serve` refuses a non-loopback bind without it.
CMD ["python", "-m", "src.main", "serve", "--host", "0.0.0.0", "--port", "8010"]
