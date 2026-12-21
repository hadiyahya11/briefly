# Briefly: one container, one process (python -m briefly.bot). Long polling,
# so no port is exposed. All state (SQLite, embedded Qdrant, the FastEmbed
# model cache) lives in /app/data, which docker-compose.yml bind-mounts.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # keep any Hugging Face download cache on the volume: the non-root user can
    # write it, and it survives image rebuilds (config.MODELS_DIR is there too)
    HF_HOME=/app/data/models/hf

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes,
# not on every code change.
COPY requirements.lock .
RUN pip install -r requirements.lock

# Editable install so config.PROJECT_ROOT (parents[2] of src/briefly/config.py)
# resolves to /app, and data/ to /app/data. sources.yaml is read from src/.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-deps -e .

# uid 1000 matches the default first user on Ubuntu cloud images, so the
# bind-mounted ./data can be chowned to it on the host.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin briefly \
    && mkdir -p /app/data \
    && chown -R briefly:briefly /app/data
USER briefly

CMD ["python", "-m", "briefly.bot"]
