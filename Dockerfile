# College Vidya AI Voice Calling Platform — Backend & Cascade Voice Worker Image
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/backend

WORKDIR /app

# Runtime libs for audio processing (PortAudio/C++ runtime) and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libportaudio2 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python 3.12 dependencies cleanly: enforce uv.lock constraints for locked core packages + install worker extras
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md /app/
RUN uv export --frozen --offline --no-dev --no-hashes -o /tmp/uv-core-constraints.txt \
    && pip install --upgrade pip \
    && pip install -c /tmp/uv-core-constraints.txt ".[worker]" \
    && rm -f /tmp/uv-core-constraints.txt

# Copy application code only (secrets, venvs, frontend, logs, tests excluded by .dockerignore)
COPY agents /app/agents
COPY audio /app/audio
COPY audio_processing /app/audio_processing
COPY backend /app/backend
COPY config /app/config
COPY conversation /app/conversation
COPY deploy /app/deploy
COPY engine /app/engine
COPY llm /app/llm
COPY prompts /app/prompts
COPY runtime /app/runtime
COPY security /app/security
COPY services /app/services
COPY storage /app/storage
COPY telephony /app/telephony
COPY workflows /app/workflows

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/logs /app/storage /app/exports \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Single Uvicorn worker preserves Vobiz /answer -> /ws session affinity.
# Forwarded headers are trusted only from localhost and private Docker bridge subnets.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1,172.16.0.0/12"]
