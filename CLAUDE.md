# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Briefly** is a Telegram bot that sends a daily recap of news on chosen topics (AI/tech, Science, Sports) and lets the user reply to any story to discuss it with an LLM. What sets it apart is cross-source story clustering: articles about the same story from several outlets are grouped, summarized once, and annotated with where the sources agree or differ. It's a portfolio project and was previously a different idea ("StratAgent"); the folder is still named `strat-agent`.

**Workflow (since 2026-12-08, fast track to a deployed demo):** subagents implement the code, and the user learns from the result.
1. The main assistant writes a task brief for each step.
2. The `implementer` agent builds it.
3. The `code-reviewer` agent reviews it (read-only; at most 2 fix rounds).
4. The `test-writer` agent adds tests (it never edits `src/`).
5. The main assistant runs the suite plus a real smoke check, then commits and pushes (one commit per step).

The agents live in `.claude/agents/`. After each milestone, the main assistant writes `docs/milestones/M<n>-<name>.md`: purpose, implementation, decisions, concept links and a quiz with answers in `<details>`, all linked from `docs/interview-prep.md`. There is one final mock interview at the end. The roadmap and timeline are in `PROGRESS.md`.

## Commands

```bash
conda activate briefly                                 # Python 3.11
pip install -r requirements.txt && pip install -e .   # editable install of src/briefly
cp .env.example .env                                  # GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, ADMIN_CHAT_IDS (+ optional ACCESS_MODE, ALLOWED_CHAT_IDS)
pytest                                                # tests/ (no network, fake LLM)
pytest tests/test_x.py::test_name                     # single test
```

Each stage has its own entry point as it gets built: `python -m briefly.ingest`, `python -m briefly.cluster`, `python -m briefly.digest`, `python -m briefly.bot`.

## Architecture

One process: python-telegram-bot's `JobQueue` schedules ingestion (every `INGEST_EVERY_HOURS`, which also prunes chat history older than `CHAT_TURN_RETENTION_DAYS` once a day) and a digest tick every 15 minutes that delivers to each user whose own `/time` + `/timezone` has come (`bot/delivery.py`; `users.last_digest_on` = once per local day). The bot uses long polling, so it needs no public URL.

1. **Ingest** (`ingest/`): RSS feeds from `src/briefly/sources.yaml` (topic → feed URLs) go through feedparser, then trafilatura for full text. Articles are deduped by URL/content hash and stored in SQLite (`data/briefly.sqlite`).
2. **Index** (`index/`): FastEmbed embeddings go into local embedded Qdrant (`data/qdrant_storage`) with a named dense vector `"dense"` (`BAAI/bge-small-en-v1.5`, 384-d) and a BM25 sparse vector `"text"` (IDF modifier). Hybrid search fuses the two with RRF.
3. **Cluster**: within each topic, over the last `CLUSTER_WINDOW_HOURS`, agglomerative clustering on cosine distance. Clusters are ranked by number of distinct sources, then recency.
4. **Digest** (`llm/`): one structured Gemini call per topic (Pydantic `response_schema`) keeps usage within the free tier. Digests and Telegram message ID → cluster mappings are stored in SQLite.
5. **Chat** (`bot/`): a reply to a story message is answered from that cluster's full articles, plus archive hybrid search for background and the last N chat turns; general knowledge only for definitions/background, labelled by source. Per-job Gemini models: digests use `GEMINI_MODEL` (Flash, ~3 calls/day), chat uses `CHAT_GEMINI_MODEL` (Flash-Lite, larger free-tier quota). Answers are labelled by source; when the first answer flags a search or leans on general knowledge, `web/` searches Tavily (global daily cap) and a second call answers with cited web results.
6. **Users and access** (`bot/app.py`, `users` table): with `ACCESS_MODE=open` (default) any private chat is registered on first contact, up to `MAX_USERS`; `allowlist` keeps the M4 `ALLOWED_CHAT_IDS` behaviour; `ADMIN_CHAT_IDS` always pass. Each user picks topics with inline buttons (`/start`, `/topics`); digests are still built once per topic per day and sent to the users who chose that topic (a topic nobody wants is not built). Each user also sets a delivery time and timezone (`/time`, `/timezone`), can `/pause`/`/resume` the daily digest, read `/privacy`, and `/forget` their data (deletes the chat's rows); digests stay shared by every user whatever their timezone.

`src/briefly/config.py` is the single source of truth for paths (all built from `PROJECT_ROOT`, so commands work from any directory), model names, tunables and secrets.

## Environment notes

- The machine is an Intel MacBook with no GPU: LLM work goes to the Gemini API and only embeddings run locally.
- Gemini free-tier rate limits are low. Batch work into few calls and retry with backoff on HTTP 429.
- `data/` is gitignored, including the SQLite database and the Qdrant store.
- The project has its own git repo (branch `main`), nested inside a repo rooted at the home directory. Run git commands from the project root.
