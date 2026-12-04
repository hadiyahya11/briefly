# Progress log

Where Briefly stands against the milestones in the plan. Update this file at the end of each work session.

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Rename and clean up (package, deps, env, CLAUDE.md) | Done |
| 1 | Ingestion: sources, SQLite, fetch, full text, dedupe | Done (2026-12-01) |
| 2 | Index and clustering | Not started |
| 3 | Digest (Gemini) | Not started |
| 4 | Telegram bot | Not started |
| 5 | Polish and deploy | Not started |

## Done so far

### Foundation
- `pyproject.toml`: src layout with an editable install. It ships `sources.yaml` as package data.
- `requirements.txt`, `.env.example`, `.gitignore`, `CLAUDE.md`.
- `src/briefly/config.py`: paths built from `PROJECT_ROOT`, model names, tunables and secrets.
- `src/briefly/sources.yaml`: 3 topics (`ai`, `science`, `sports`) and 16 RSS feeds. Each topic mixes specialist and general outlets so that stories overlap across sources.
- `src/briefly/sources.py`: `load_sources()` parses and validates the YAML into frozen `Topic`/`Feed` dataclasses.
- `src/briefly/db.py`: the SQLite `articles` table with two dedupe layers (`url` UNIQUE, indexed `content_hash`). Timestamps are ISO-8601 UTC strings, and the `embedded` flag is there for M2. The helpers are `connect`, `init_db`, `to_utc_iso`, `url_exists`, `content_exists`, `insert_article` and `count_articles`.

### M1 – `src/briefly/ingest/fetch.py`
1. **Constants and logger:** timeout, worker count, User-Agent, hash prefix length, max entry age (3 days), and tracking parameters (`utm_*`, `at_*`, `fbclid`, ...).
2. **`normalize_url`:** lowercases the scheme and host, drops tracking parameters and the `#fragment`, and strips the trailing slash.
3. **`content_hash`:** sha256 of the normalized title plus the first 1000 characters of the normalized text.
4. **`make_client` / `fetch_feed`:** one shared `httpx.Client` per run. `fetch_feed` downloads the XML (with `raise_for_status`), then calls `feedparser.parse`. It warns on `bozo` and never raises: a broken feed returns `[]`.
5. **`Candidate` / `create_candidate`:** turns a feed entry into a typed candidate with a normalized URL, an HTML-free summary and a UTC `published_at` (falls back to now, future dates clamped). It skips entries without a link or title, and entries older than 3 days.
6. **`collect_candidates`:** loops over topics and feeds. It skips URLs already in the DB and URLs already seen in this run (the first topic wins), and returns `(candidates, stats)` with per-(topic, source) counts. A first test run found 360 candidates, and every feed responded.
7. **`extract_text`:** downloads an article page with the shared client and skips non-HTML content and pages over 5 MB. It runs `trafilatura.extract` (no comments or tables; `favor_precision` was removed because texts came out short) and never raises: a failure returns `""`. Test findings: most outlets extract well. Nature is paywalled (about 400 characters), Phys.org returns 403 to our User-Agent, and Ars, The Verge and TechCrunch came out shortish.
8. **`store_article` / `download_and_store`:** a `ThreadPoolExecutor` (8 workers, candidates shuffled across outlets) runs `extract_text`. The main thread stores each result with its own commit. `text` is stored as extracted, possibly empty, and the hash falls back to the summary. Stats gain `new`, `duplicate`, `no_text` and `short_text`. Full run: 343 articles in 24 s, 30 with no text and 21 short. A second run found 1 new article.
9. **`ingest_all` and `python -m briefly.ingest`:** `ingest_all(conn, topics=None)` is the entry point the bot will reuse. The CLI (`ingest/__main__.py`) has `--topic` and `-v`, and prints a per-source table with a TOTAL row plus the article counts in the database. Checked: a second run gives 0 new, and the CLI works from any directory.
10. **Extraction quality check (2026-12-01):** 325 articles from 16 sources. **99% of articles from full-text sources have ≥500 characters** (89.8% overall, counting summary-only Phys.org), and a second run adds 0 duplicates. Both M1 criteria pass. Changes made:
    - **Phys.org** blocks every non-browser client (403/400) by policy, so it's `full_text: false` in `sources.yaml`: pages aren't downloaded and the feed summary (about 350 characters) is kept. This uses the new `Feed.full_text` / `Candidate.full_text` fields and the `summary_only` stat.
    - **Video pages** (`/video/`, `/videos/` in the URL; BBC, BBC Sport, Guardian) are skipped in `create_candidate`. They were 20 of the 21 short texts.
    - **Nature correction notices** (titles starting with "Author/Publisher Correction:", "Retraction Note:") are skipped. The rest of Nature's feed is news and comment with full text, so there's no paywall problem.
    - `favor_precision` stays off: Ars, The Verge and TechCrunch now give full articles.
    - Accepted noise, to handle later if it hurts clustering or summaries: footers ("Related topics", newsletter sign-ups), the "Sponsored" prefix on some MIT TR pieces, and very long list pages (Guardian Cyber Monday deals at 134k characters, ESPN rankings). M2 embeds title + first paragraph, so long texts don't matter there; M3 should truncate texts in prompts.
11. **Tests:** 181 pytest tests in `tests/` (sources, db, fetch, CLI), with no network (`httpx.MockTransport`) and temporary DBs. The `test-writer` subagent writes them after each reviewed step. `load_sources` now type-checks the YAML (found by a test).

## Roadmap (planned 2026-12-04)
About 10 h/week, no hard deadline. The goal is a portfolio-ready GenAI project as fast as possible, while learning. Every milestone ends with an **interview check**: a mock interview about that milestone, saved in [`docs/interview-prep.md`](docs/interview-prep.md). Items marked *(optional)* are skipped unless there's time.

| Week | Dates (approx.) | Milestone | Hours |
|---|---|---|---|
| 1 | Dec 7–13 | **M2 Index + clustering** | ~13 |
| 2 | Dec 14–20 | **M3 Digest (Gemini)** | ~10 |
| 3–4 | Dec 21–Jan 3 | **M4 Telegram bot + RAG chat** | ~15 |
| 5 | Jan 4–10 | **M5 Polish, eval write-up, deploy** | ~10 |

Target: done by mid-January (about a week of slack).

**M2: Index and clustering**
1. GitHub Actions CI running `pytest`, with a badge.
2. DB helpers: `articles_to_embed`, `mark_embedded`, `articles_in_window`.
3. `index/store.py`:
   - a Qdrant collection with the dense vector `"dense"` (bge-small, 384 dimensions, cosine) and the sparse vector `"text"` (BM25, IDF);
   - embeds title + lead;
   - point ID = article id; payload holds topic, source and published_at;
   - `index_pending`.
4. `hybrid_search(query, topic, since, exclude_ids, limit)`: dense and sparse prefetch, fused with RRF.
5. `python -m briefly.index`.
6. `cluster.py`: agglomerative clustering on cosine distance over the window, ranked by number of distinct sources, then recency.
7. `python -m briefly.cluster --topic ai [--threshold]`.
8. `eval/`: about 60 hand-labelled pairs give precision and recall per threshold; the chosen threshold goes in `config.py`.
9. *(optional)* Prune old articles from SQLite and Qdrant.
10. Interview check M2.

**M3: Digest**
1. Gemini model ID and limits → `config.GEMINI_MODEL`.
2. `llm/schemas.py`: `StoryDigest` and `TopicDigest`.
3. `llm/prompts.py`: article texts truncated to about 3k characters; only the given IDs may be cited.
4. `llm/client.py`: `generate_structured`, retry with backoff on 429/503, call logging, and a `FakeLLM` for tests.
5. `digest.py`: one call per topic; source IDs are validated; results stored in the `digests` and `digest_stories` tables.
6. `python -m briefly.digest`.
7. Interview check M3.

**M4: Telegram bot**
1. BotFather token and chat ID.
2. `bot/app.py`: allowlist and commands.
3. JobQueue:
   - ingest + index every 3 h in a thread with its own connection;
   - a daily digest.
4. `bot/format.py`: HTML, split at 4,096 characters.
5. A `story_messages` map.
6. *(optional)* Inline buttons.
7. Reply-to-story RAG chat: cluster articles + hybrid-search background + last N turns, with citations and a cooldown.
8. `python -m briefly.bot`.
9. Interview check M4.

**M5: Polish and deploy**
1. End-to-end test with the fake LLM.
2. Dockerfile.
3. An always-on host (about 1 GB RAM).
4. README: pitch, architecture diagram, demo GIF, eval table, CI badge.
5. Final mock interview.
6. *(optional)* `robots.txt` check, summary-quality checks, multi-user.

## Next steps
Start M2, steps 1–3 (CI, DB helpers, `index/store.py`).

## Design decisions
- **SQLite and Qdrant together:** SQLite is the source of truth (articles, clusters, digests, message map, chat history). Qdrant is a search index that can be rebuilt from it, linked by the article `id`.
- **Dedupe** (no duplicate copies of the same article) is different from **clustering** (grouping different articles about the same story).
- All ingestion code stays in `fetch.py` for now. If it grows, split it into `fetch.py` (network and helpers) and `pipeline.py` (orchestration).
