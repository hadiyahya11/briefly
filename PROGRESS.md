# Progress log

Where Briefly stands against the milestones in the plan. Update this file at the end of each work session.

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Rename and clean up (package, deps, env, CLAUDE.md) | Done |
| 1 | Ingestion: sources, SQLite, fetch, full text, dedupe | In progress (steps 1–9 and 11 done; step 10 left) |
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
11. **Tests:** 132 pytest tests in `tests/` (sources, db, fetch, CLI), with no network (`httpx.MockTransport`) and temporary DBs. The `test-writer` subagent writes them after each reviewed step. `load_sources` now type-checks the YAML (found by a test).

## Next steps (M1)
10. Verify: a second run adds ≈0 articles. Check average text length per source and drop outlets that extract badly.

## Design decisions
- **SQLite and Qdrant together:** SQLite is the source of truth (articles, clusters, digests, message map, chat history). Qdrant is a search index that can be rebuilt from it, linked by the article `id`.
- **Dedupe** (no duplicate copies of the same article) is different from **clustering** (grouping different articles about the same story).
- All ingestion code stays in `fetch.py` for now. If it grows, split it into `fetch.py` (network and helpers) and `pipeline.py` (orchestration).
