# Calley voice worker. Build from the repository root:
#   docker build -t calley .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_TORCH_BACKEND=cpu \
    UV_LINK_MODE=copy \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN mkdir -p src/pipecat && touch src/pipecat/__init__.py \
    && uv sync --frozen --no-dev --no-install-project \
        --extra runner --extra websocket --extra sarvam --extra google \
        --extra openai --extra openrouter --extra silero --extra local-smart-turn \
        --extra mcp --extra redis

COPY src ./src
COPY calley ./calley
RUN uv sync --frozen --no-dev \
        --extra runner --extra websocket --extra sarvam --extra google \
        --extra openai --extra openrouter --extra silero --extra local-smart-turn \
        --extra mcp --extra redis

# Session JSON and logs live here; mount a volume to keep them.
VOLUME /app/calley/data

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fs http://localhost:7860/ >/dev/null || exit 1

CMD ["/app/.venv/bin/python", "-m", "calley.web_server"]
