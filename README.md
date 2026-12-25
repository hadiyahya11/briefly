# Briefly

[![tests](https://github.com/hadiyahya11/briefly/actions/workflows/tests.yml/badge.svg)](https://github.com/hadiyahya11/briefly/actions/workflows/tests.yml)

**A Telegram bot that sends you a daily news recap on the topics you choose, and lets you reply to any story to discuss it with an LLM.**

**Try it:** [t.me/Briefly_yh11_bot](https://t.me/Briefly_yh11_bot). Send `/start`, pick your topics, then `/digest`.

Most news bots summarize one article at a time. Briefly groups articles from several outlets about the **same story**, summarizes each group once, and points out **where the sources agree and where they differ**. Replying to a story starts a grounded chat: answers come from that story's full articles plus a search of the archive, and each answer says where its facts come from (📰 articles, 🌐 web, ℹ️ general knowledge).

## How it works

```mermaid
flowchart LR
    A[32 RSS feeds, 6 topics<br/>AI · Science · Sports<br/>Business · World · Climate] -->|feedparser + trafilatura<br/>full text, URL/hash dedupe| B[(SQLite)]
    B -->|FastEmbed bge-small<br/>+ BM25| C[(Qdrant<br/>dense + sparse)]
    C -->|agglomerative clustering<br/>cosine, threshold 0.19| D[Story clusters<br/>ranked by # sources]
    D -->|1 structured Gemini call per topic| E[Daily digest]
    E -->|Telegram, per-user time| U((User))
    U -->|reply to a story| F[RAG chat<br/>cluster articles + hybrid search RRF<br/>+ Tavily web fallback]
    F --> U
```

| Stage | What it does |
|---|---|
| **Ingest** | RSS → full-text extraction (trafilatura) → dedupe by normalized URL and content hash → SQLite. 99% of full-text sources give ≥500 characters. |
| **Index** | Local FastEmbed embeddings (`BAAI/bge-small-en-v1.5`, 384-d) plus BM25 sparse vectors in embedded Qdrant, fused with Reciprocal Rank Fusion. |
| **Cluster** | Agglomerative clustering on cosine distance over a 36 h window. The threshold was **chosen by an evaluation**: LLM-labelled pairs checked by me, then a sweep picked by F0.5 (precision 0.92). Precision matters more because a wrong merge corrupts a summary. |
| **Digest** | One Gemini call per topic with a Pydantic `response_schema`. Cited article IDs are validated, so the output is always well-formed and grounded. |
| **Chat** | Reply-to-story RAG over the cluster's articles, archive hybrid search and recent turns. When the answer needs fresher facts, a two-stage Tavily web search runs (daily cap). Questions are queued per chat (FIFO). |
| **Product** | Open sign-up up to a user cap, an inline topic picker, 3 or 5 stories per topic (`/stories`), per-user delivery time and timezone, `/pause`, `/privacy`, `/forget`, and fair-use caps per user and globally so free-tier quotas can't be exhausted. Admins get `/stats`. |

## Deployment

Briefly runs 24/7 in **Docker on a free-tier cloud VM** (runbook: [`docs/deploy.md`](docs/deploy.md)).

- **One container, one process.** python-telegram-bot's JobQueue schedules ingestion every few hours and a digest tick every 15 minutes. Embedded Qdrant needs a single process, which keeps the system simple.
- **Long polling**, so there are no open ports, no domain and no TLS to manage. The VM only makes outbound HTTPS calls.
- **State on a bind-mounted volume** (`./data`: SQLite, Qdrant, the model cache), so it survives rebuilds. SQLite is the source of truth, and Qdrant can be rebuilt from it.
- **Reproducible build:** `requirements.lock` pins every dependency, and the image runs as a non-root user with secrets passed through `env_file`, never baked in.
- **Auto-deploy:** every push to `main` deploys to the VM over SSH once the tests pass (GitHub Actions, a forced-command deploy key and [`scripts/deploy.sh`](scripts/deploy.sh), which waits for the bot to report ready).
- **Operations:** `restart: unless-stopped`, graceful shutdown (tini plus a 30 s grace period), size-capped log rotation in line with the 14-day log retention promised in `/privacy`.
- **Cost control:** the digest runs on Gemini Flash (one call per topic someone follows: 3 a day by default, at most 6) and chat on Flash-Lite with separate quotas. Per-user and global daily caps keep usage inside the free tiers.

## Quality

- **2,190+ unit tests** (pytest, offline, with a fake LLM), run in CI on every push.
- A clustering evaluation sets the distance threshold (see `docs/milestones/M3-digest-and-llm.md`).

## Run locally

```bash
conda create -n briefly python=3.11 && conda activate briefly
pip install -r requirements.txt && pip install -e .
cp .env.example .env        # GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, ADMIN_CHAT_IDS
python -m briefly.bot       # or: docker compose up -d --build
pytest
```

Stack: Python 3.11 · python-telegram-bot · Gemini (google-genai) · Qdrant · FastEmbed · scikit-learn · trafilatura · SQLite · Docker
