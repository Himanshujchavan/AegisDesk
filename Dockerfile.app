FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# ffmpeg is only a safety net for unusual browser audio formats; faster-whisper decodes via PyAV.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# BuildKit cache mount: re-builds reuse downloaded wheels (big win on slow connections).
# No spaCy language model is needed: Presidio runs with a regex-only (no-op) NLP engine.
COPY requirements-app.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout=120 --retries=5 -r requirements-app.txt

# Pre-bake the embedding model and the Whisper weights so the first request is fast
# and a fresh `docker compose up` needs no extra downloads.
ARG WHISPER_MODEL=tiny
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" && \
    python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"

COPY pytest.ini .
COPY app ./app
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests

EXPOSE 7860

CMD ["python", "-m", "app.ui"]
