# Progress log

Where Briefly stands against the milestones in the plan. Update this file at the end of each work session.

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Rename and clean up (package, deps, env, CLAUDE.md) | Done |
| 1 | Ingestion: sources, SQLite, fetch, full text, dedupe | Done (2026-12-01) |
| 2 | Index and clustering | Done 2026-12-08 |
| 3 | Digest (Gemini) | Done 2026-12-09 |
| 4 | Telegram bot | Done 2026-12-14 |
| 5 | Smarter answers and capacity | Done 2026-12-15 |
| 6 | Multi-user product | Steps 1–3 done 2026-12-21 (users, delivery, privacy, caps, /stats); 2026-12-25: /stories (3 or 5) and 3 new topics; M6 doc pending |
| 7 | Deploy and showcase | Live 2026-12-21 on a GCP e2-micro (Docker, us-central1); README done; 2026-12-25: auto-deploy from GitHub Actions; GIF, M7 doc, mock-interview doc pending |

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

### M2: `src/briefly/index/` (steps 1–5, 2026-12-04, user-implemented and reviewed)
1. **CI:** GitHub Actions runs `pytest` on each push to `main` and on PRs.
2. **DB helpers:** `articles_to_embed`, `mark_embedded`, `articles_in_window`, then `get_articles`, `reset_embedded` and `count_embedded`.
3. **`store.py`:**
   - a local Qdrant collection with the `"dense"` vector (bge-small, 384 dimensions, cosine) and the `"text"` BM25 sparse vector (IDF);
   - cached FastEmbed models in `data/models`;
   - `embedding_text` = title + 500-character lead;
   - `index_pending` upserts each batch *before* marking it embedded, so it's crash-safe.
4. **`hybrid_search`:** dense and sparse prefetch fused with RRF, a `mode` switch (hybrid/dense/sparse), and filters on topic, `since` and `exclude_ids`. Examples:
   - "post-quantum encryption" is a paraphrase: dense helps, and hybrid keeps the best of both;
   - "Mendoza" is a rare name: BM25 finds exactly the 2 ESPN articles.
5. **`python -m briefly.index`** handles index, `--rebuild` and `--search` (`--mode/--topic/--limit`), with a SQLite/Qdrant consistency check and a friendly error for the Qdrant folder lock. The first real index was 680 articles in 34 s.

350 tests passing.

## Roadmap (fast track, re-planned 2026-12-08)
The goal is **deployed and demo-ready as soon as possible.** Subagents implement each step (`implementer` → `code-reviewer` → `test-writer`, orchestrated by the main assistant), with one commit per step. After each milestone, `docs/milestones/M<n>-<name>.md` gives a summary with concept links and an interview quiz. A final mock interview comes at the end. Hosting will be a cheap VPS with Docker.

| Days | Work | Needs from the user |
|---|---|---|
| 1 | Agent setup, M2 clustering, M1 and M2 docs and quizzes | — |
| 2–3 | **M3:** LLM client, digest, clustering eval (Gemini labels pairs) | Gemini API key, spot-check about 20 labels |
| 4–5 | **M4:** Telegram bot and reply-to-story RAG chat | BotFather token and chat ID, Telegram test |
| 6–7 | **M5:** Docker, VPS deploy, prune, README and GIF, final mock interview | Create the VPS, record the GIF |

Target: demo-ready around 2026-12-15.

**M2 (remaining):**
- the `cluster/` package: `clustering.py` with agglomerative clustering (cosine distance, average linkage, a distance threshold) and ranking by distinct sources → size → recency;
- the `python -m briefly.cluster` CLI.

**M3:**
- `llm/client.py` (google-genai, Pydantic `response_schema`, backoff on 429/503, call logging, `FakeLLM`), `schemas.py` and `prompts.py`;
- `digest.py`: one call per topic, cited IDs validated, the `digests` / `digest_stories` tables;
- `eval/`: LLM-labelled pairs → precision/recall per threshold → `CLUSTER_DISTANCE_THRESHOLD`.

**M4:**
- `bot/app.py`: allowlist and commands;
- JobQueue: ingest + index every 3 h in a thread with its own connection, plus the daily digest;
- one Qdrant client per process;
- HTML formatting;
- the `story_messages` and `chat_turns` tables;
- reply-to-story RAG chat: cluster articles + hybrid-search background + last N turns, with citations and a cooldown (replaced by a FIFO queue in M5).

**M5:**
- Dockerfile and docker-compose;
- pruning articles older than 60 days;
- `docs/deploy.md` (VPS runbook);
- README: pitch, diagram, GIF, eval table, badge;
- an end-to-end test with `FakeLLM`.

### M2: clustering (2026-12-08, agent-implemented)
- **`src/briefly/cluster/`:**
  - agglomerative clustering (cosine distance, average linkage, `CLUSTER_DISTANCE_THRESHOLD = 0.20`) over the stored dense vectors of the 36 h window;
  - ranking by distinct sources → size → recency;
  - the `python -m briefly.cluster [--topic] [--threshold] [--stats]` CLI.
- **Threshold sweep, 0.15–0.30:** wrong merges start at 0.23. The value is provisional until the M3 eval.
- **Real window:** ai has 5 multi-source clusters, science 1 (NASA Roman telescope: Guardian + BBC + Phys.org), sports 7.
- 435 tests passing.
- Study docs: `docs/milestones/M1-ingestion.md`, `M2-index-and-clustering.md`.

### M3: digest, LLM layer and eval (2026-12-08/09, agent-implemented)
- **`llm/`:**
  - `GeminiClient` (`gemini-3.5-flash` + fallbacks) with Pydantic structured output, backoff with jitter on 408/429/5xx, a 300 s deadline, one parse retry, thinking level low (183 s → 13 s), temperature left at the default;
  - `FakeLLM` for tests;
  - prompts with `<story>`/`<article>` blocks, tag defusing, 3k characters per article and at most 6 articles per story.
- **`digest/`:**
  - one call per topic;
  - answers matched to clusters by `story_n`, cross-checked against cited ids;
  - cited ids validated;
  - saved atomically to `digests` / `digest_stories` / `digest_story_articles` (the full cluster plus a `cited` flag);
  - `python -m briefly.digest`.
- **`eval/`:** 120 stratified pairs labelled by Gemini (4 calls), 20 checked by hand (85% agreement), full-window re-clustering sweep. **The threshold is now 0.19** (best F0.5: P 0.917, R 0.647; precision collapses above about 0.24).
- 916 tests passing.
- Study doc: `docs/milestones/M3-digest-and-llm.md`.

### M4: Telegram bot and RAG chat (2026-12-14, agent-implemented, live as @Briefly_yh11_bot)
- **`bot/`:**
  - one long-polling process;
  - an access gate (TypeHandler in group -1);
  - /start /help /topics /sources /digest (non-blocking, reuses today's digest);
  - one HTML message per story, recorded in story_messages;
  - JobQueue: ingest + index every 4 h, digest at 08:00 Europe/Paris;
  - blocking work in to_thread, a SQLite connection per thread, one Qdrant client behind a per-call lock (`LockedQdrant`; local Qdrant isn't thread-safe);
  - the token redacted from logs.
- **`chat/`:**
  - reply to a story (or to the bot's answer), or type a plain follow-up within 30 min;
  - context: the cluster articles + hybrid-search background (similarity floor 0.70) + the last 6 turns;
  - cited ids validated; turns recorded after the send.
- **Reliability (from the live run: 429 quota, 503/504 overload):** flash-lite as the first fallback, 2 retries per model, a separate chat client (60 s budget), a "Gemini is busy" note.
- 1316 tests passing.
- Study doc: `docs/milestones/M4-bot-and-rag.md`.

### M5: smarter answers and more capacity (2026-12-14/15, agent-implemented)
- **Per-job models:** digest on `gemini-3.5-flash`; chat on `gemini-3.5-flash-lite` → `3.1-flash-lite` → `3.5-flash`. The free quota is per model; Flash ran out after ~20 requests a day. Groq was dropped: its free tier is 100 RPD, 8K TPM.
- **Answer provenance:** `source` (articles/general/web/mixed) reconciled against the citations; labels 📰 / ℹ️ / 🌐; general knowledge only for definitions and background.
- **Two-stage web search (Tavily):**
  - triggered when the model flags it, or when the answer relies on general knowledge;
  - 3 snippets; 30/day cap (20 for the general trigger);
  - query capped and never logged; web text defused;
  - stage 2 skipped after a slow stage 1; any stage-2 error falls back to stage 1.
- **Per-chat FIFO queue** instead of the 10 s cooldown (max 3 waiting); plain follow-ups resolved when their turn comes.
- 1625 tests passing.
- Study doc: `docs/milestones/M5-smarter-answers.md`.

### After launch (2026-12-25, agent-implemented)
- **Live for 3 days without a restart:** daily digests, ingest every 4 h, 2 users. Logs show Telegram polling drops (`NetworkError`, PTB retries) and Gemini 503/504 most mornings, absorbed by the fallback model.
- **Auto-deploy (M7 step 2):**
  - the `deploy` job in `.github/workflows/tests.yml` runs after pytest on a push to main (or by hand with a sha, for rollback);
  - it SSHes with a deploy key whose forced command is `scripts/deploy.sh` (`restrict`, pinned known_hosts);
  - the script resets to the tested sha, builds, and restarts only if the image or config changed;
  - it then waits for `bot ready:` plus 30 s with no restart;
  - a docs-only push leaves the bot running. A code push takes about 3 min 20 s.
- **Web search when asked:**
  - `asks_for_search` (a narrow regex: "search for", "google it", "look it up", "any updates", "what's the latest on", "what happened next", "since then"…) adds the `asked` trigger;
  - the prompt now flags a search when a story fact is missing from the articles.
  - Fixes the live miss on "Check what happened next".
- **`/stories`:** each user chooses 3 or 5 stories per topic. The digest is still built once with 5; it is trimmed at send time and the header rebuilt.
- **Topic catalog:**
  - **New topics:** `business`, `world` and `climate`, with 16 new feeds (32 in all). 98.6% of full-text articles have ≥500 characters.
  - **Opt-in:** the new topics are opt-in (`DEFAULT_TOPICS` = ai/science/sports), so Gemini usage only grows when someone follows them.
  - **First clustering run (Christmas Day):** world had 7 multi-source stories, business 2, climate 0. Re-check climate on a weekday.

## Next steps
**Goal (user, 2026-12-15):** a public link recruiters can try, built like a product.
- **M6, multi-user product:** open access with caps and a max number of users; a `users` table; onboarding; an inline-keyboard topic picker from a catalog; per-user delivery time; per-user/global caps (free tier); /pause /forget /privacy; admin /stats; 2–3 new topics.
- **M7, deploy and showcase:** Docker, VPS, README with a "Try it" link and GIF, monitoring, pruning, final mock interview.
  - Deploy checklist: Docker logging must rotate and delete the bot's logs after `LOG_RETENTION_DAYS` (14 days), as `/privacy` promises (e.g. the `local` or `json-file` driver with `max-size`/`max-file` sized for that, or the host's journald retention).

Each starts only on the user's go. Plan: ~/.claude/plans/compressed-jumping-whale-of-e67be6a9-9243-4b90-8aba-25e6f4a5cb4a.md

## Design decisions
- **SQLite and Qdrant together:** SQLite is the source of truth (articles, clusters, digests, message map, chat history). Qdrant is a search index that can be rebuilt from it, linked by the article `id`.
- **Dedupe** (no duplicate copies of the same article) is different from **clustering** (grouping different articles about the same story).
- All ingestion code stays in `fetch.py` for now. If it grows, split it into `fetch.py` (network and helpers) and `pipeline.py` (orchestration).
