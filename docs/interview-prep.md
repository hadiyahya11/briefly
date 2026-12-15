# Interview prep: Briefly

Study sheet for talking about Briefly in interviews. Each milestone has its own study doc in `docs/milestones/`: purpose, implementation, decisions and trade-offs, concept links and a quiz with model answers. The whole project gets one mock interview at the end.

**Milestone docs:**
- [M1: Ingestion](milestones/M1-ingestion.md)
- [M2: Index and clustering](milestones/M2-index-and-clustering.md)
- [M3: Digest, LLM layer and clustering eval](milestones/M3-digest-and-llm.md)
- [M4: Telegram bot and RAG chat](milestones/M4-bot-and-rag.md)
- [M5: Smarter answers and more capacity](milestones/M5-smarter-answers.md)
- M6: Multi-user product (planned)

**How to use it:** read the talking points, then answer each question out loud *without looking*, in about 1 minute. A good answer covers **what** you did, **why** (the trade-off you made) and **what you'd improve**.

---

## The pitch (30 seconds)
Briefly is a Telegram bot that sends a daily news recap on AI, science and sports, and lets you reply to any story to discuss it with an LLM. What sets it apart is **cross-source clustering**: articles from different outlets about the same story are grouped, summarized once, and annotated with where the sources agree and differ. Under the hood, it's an ingestion pipeline, hybrid vector search, clustering, structured LLM generation and RAG chat.

---

## M1: Ingestion (done 2026-12-01)

**What was built:**
- RSS feeds from 16 outlets, listed in `sources.yaml` and validated on load.
- Full-text extraction with trafilatura.
- Two-layer dedupe: a normalized URL, then a content hash.
- SQLite storage, and parallel downloads with a thread pool.
- A CLI with a per-source report, and 181 offline tests.

**Key talking points:**
- **Data source:** "RSS feeds plus full-text extraction", not "scraping". The bot only fetches pages that the publishers list in their own feeds, sends a clear User-Agent, and downloads each article once.
- **Dedupe vs clustering:** dedupe removes *copies* of one article. Clustering groups *different* articles about one story. Without dedupe, one article seen 3 times would look like "3 sources agree".
- **URL normalization:** lowercase the host, drop `utm_*` / `at_*` / `fbclid` and the `#fragment`, and strip the trailing slash.
- **Content hash:** sha256 of the normalized title plus the first 1,000 characters of text. It catches syndicated copies published under different URLs.
- **Concurrency:** downloads are I/O-bound, so threads help despite the GIL: 343 articles in 24 s instead of about 6 minutes. **The SQLite connection stays in the main thread**, because sqlite3 connections can't be shared across threads. Workers only download and extract.
- **One commit per article:** no long write lock (the bot will write to the same DB later), and a crash doesn't lose earlier work.
- **Robustness:** a broken feed or page is logged and skipped, never crashes the run (`fetch_feed` returns `[]`, `extract_text` returns `""`).
- **Data quality, measured:** 99% of full-text articles have 500+ characters. Fixes were driven by data:
  - Phys.org blocks bots, so it's summary-only rather than disguising the bot.
  - Video pages and journal correction notices are skipped.
- **Testing:** `httpx.MockTransport` gives a fake HTTP server, `tmp_path` gives a temporary database, and `now` is passed in so tests are deterministic. A test caught a real bug: wrongly typed YAML raised the wrong exception.
- **SQLite + Qdrant:** SQLite is the source of truth, and Qdrant is a search index that can be rebuilt from it, linked by the article id.

**Mock interview questions** (warm-up, not yet run):
1. Walk me through what happens when ingestion runs.
2. How do you avoid storing the same article twice? Why two layers?
3. Why threads and not asyncio or multiprocessing? What about the GIL?
4. Why can't the worker threads write to SQLite?
5. One outlet starts returning 403. What happens, and what did you do about Phys.org?
6. How did you decide extraction was "good enough"? What metric did you use?
7. How do you test code that downloads web pages without using the network?
8. Why SQLite and not Postgres? When would you switch?
9. What would you improve in ingestion? (`robots.txt`, retries, per-domain rate limits, boilerplate cleanup)

**Your answers / feedback:** *(filled in after the mock interview)*

---

## Final mock interview (after M7)
*(to be run and recorded at the end of the project)*
