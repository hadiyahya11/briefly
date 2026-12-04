# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Briefly** is a Telegram bot that sends a daily recap of news on chosen topics (AI/tech, Science, Sports) and lets the user reply to any story to discuss it with an LLM. What sets it apart is cross-source story clustering: articles about the same story from several outlets are grouped, summarized once, and annotated with where the sources agree or differ. It's a portfolio project and was previously a different idea ("StratAgent"); the folder is still named `strat-agent`.

The user writes most of the code themselves. Guide with steps, documentation links and reviews; write code only when asked. After a step is implemented and reviewed, use the `test-writer` subagent (`.claude/agents/test-writer.md`) to add tests if needed; it never edits `src/`. The original plan is in `~/.claude/plans/hashed-crafting-orbit.md`; the current roadmap and timeline (M2 to M5) are in `PROGRESS.md`. Every milestone ends with a mock interview check about it, recorded in `docs/interview-prep.md`.

## Commands

```bash
conda activate briefly                                 # Python 3.11
pip install -r requirements.txt && pip install -e .   # editable install of src/briefly
cp .env.example .env                                  # GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, ALLOWED_CHAT_IDS
pytest                                                # tests/ (no network, fake LLM)
pytest tests/test_x.py::test_name                     # single test
```

Each stage has its own entry point as it gets built: `python -m briefly.ingest`, `python -m briefly.cluster`, `python -m briefly.digest`, `python -m briefly.bot`.

## Architecture

One process: python-telegram-bot's `JobQueue` schedules ingestion (every `INGEST_EVERY_HOURS`) and the daily digest. The bot uses long polling, so it needs no public URL.

1. **Ingest** (`ingest/`): RSS feeds from `src/briefly/sources.yaml` (topic → feed URLs) go through feedparser, then trafilatura for full text. Articles are deduped by URL/content hash and stored in SQLite (`data/briefly.sqlite`).
2. **Index** (`index/`): FastEmbed embeddings go into local embedded Qdrant (`data/qdrant_storage`) with a named dense vector `"dense"` (`BAAI/bge-small-en-v1.5`, 384-d) and a BM25 sparse vector `"text"` (IDF modifier). Hybrid search fuses the two with RRF.
3. **Cluster**: within each topic, over the last `CLUSTER_WINDOW_HOURS`, agglomerative clustering on cosine distance. Clusters are ranked by number of distinct sources, then recency.
4. **Digest** (`llm/`): one structured Gemini call per topic (Pydantic `response_schema`) keeps usage within the free tier. Digests and Telegram message ID → cluster mappings are stored in SQLite.
5. **Chat** (`bot/`): a reply to a story message is answered from that cluster's full articles, plus archive hybrid search for background and the last N chat turns.

`src/briefly/config.py` is the single source of truth for paths (all built from `PROJECT_ROOT`, so commands work from any directory), model names, tunables and secrets.

## Environment notes

- The machine is an Intel MacBook with no GPU: LLM work goes to the Gemini API and only embeddings run locally.
- Gemini free-tier rate limits are low. Batch work into few calls and retry with backoff on HTTP 429.
- `data/` is gitignored, including the SQLite database and the Qdrant store.
- The project has its own git repo (branch `main`), nested inside a repo rooted at the home directory. Run git commands from the project root.
