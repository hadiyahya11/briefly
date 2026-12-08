# M1: Ingestion, turning RSS feeds into a clean article database

> **In one sentence:** every few hours, Briefly reads the RSS feeds of 16 news outlets, downloads each *new* article, extracts its main text, and stores it once (deduplicated) in SQLite. That database feeds every later stage.

**Status:** done on 2026-12-01 · **Code:** `src/briefly/ingest/`, `db.py`, `sources.py`, `sources.yaml` · **Run:** `python -m briefly.ingest [--topic ai] [-v]`

---

## 1. Purpose: where it fits

```
 sources.yaml ──► fetch feeds ──► filter ──► download + extract ──► dedupe ──► SQLite (articles)
 (16 outlets)     (feedparser)    (new?)     (httpx + trafilatura)  (URL+hash)       │
                                                                                     ▼
                                                     M2 index → clustering → M3 digest → M4 bot
```

Every later feature depends on this data. **Clustering** needs several outlets covering the same story. **Summaries** need the real article text, not just headlines. **Chat** needs the full articles to ground its answers. If ingestion stores duplicates or junk, clustering sees fake "agreement" and the LLM summarizes noise. This is the classic **"garbage in, garbage out"** rule of ML and RAG systems.

---

## 2. How it works

| File | Role |
|---|---|
| `sources.yaml` | Topic → feeds (name, URL, optional `full_text: false`). Configuration, not code. |
| `sources.py` | `load_sources()` parses and **validates** the YAML into frozen `Topic` / `Feed` dataclasses, and raises a clear `ValueError` on bad entries. |
| `db.py` | SQLite schema plus helpers (`connect`, `init_db`, `insert_article`, `url_exists`…). Timestamps are ISO-8601 UTC strings. |
| `ingest/fetch.py` | The pipeline (below). |
| `ingest/__main__.py` | A thin CLI: arguments, logging, the report table. |

**The pipeline in `fetch.py` (`ingest_all`):**
1. **`fetch_feed`:** downloads the feed XML with httpx and parses it with feedparser. A broken feed is logged and gives `[]`, so one outlet never stops the run.
2. **`create_candidate`:** turns each entry into a `Candidate`:
   - the URL is normalized;
   - the HTML is stripped from the summary;
   - the date is converted to UTC.

   It skips entries with no link or title, entries older than 3 days, video pages, and journal correction notices.
3. **`collect_candidates`:** keeps only URLs that aren't **already in the DB** and haven't **already been seen in this run**. That check happens *before* downloading, which makes repeat runs fast.
4. **`download_and_store`:**
   - **8 worker threads** download the pages and run **trafilatura** to keep only the article body.
   - The **main thread** computes the content hash and inserts each article, committing **one article at a time**.
   - Feeds marked `full_text: false` (Phys.org, which blocks bots) are stored with their summary only.
5. **The report:** counts per (topic, source): entries, old/invalid, known, new, duplicate, no_text, short and summary.

---

## 3. Key decisions and trade-offs

| Decision | Why | Rejected alternative |
|---|---|---|
| **RSS + full-text extraction** | Feeds are the official, structured, stable way publishers list new articles. The bot only fetches pages the feed points to. | Crawling or scraping sites: brittle, impolite, and legally greyer. Paid news APIs: they cost money. |
| **Two-layer dedupe** | The **normalized URL** (`UNIQUE`) catches the same link seen again. The **content hash** (sha256 of title + first 1,000 characters) catches the same article under another URL (syndication, tracking redirects). | URL only: misses syndicated copies. Full-text hash: one changed footer breaks it. |
| **URL normalization** | `utm_*`, `fbclid` and `#fragment` don't change the page, so one article maps to one string. | Raw URLs: the same article gets stored several times. |
| **Threads for downloads** | The work is **I/O-bound** (waiting on the network). Threads release the GIL while waiting: 343 articles in 24 s instead of about 6 minutes. | asyncio: also fine, but trafilatura and sqlite3 are synchronous. Multiprocessing: overkill for I/O. |
| **SQLite writes only in the main thread** | A `sqlite3` connection must not be shared across threads. | One connection per worker: more complex, and SQLite only allows one writer at a time anyway. |
| **Commit per article** | No long write lock (the bot will write to the same DB), and a crash keeps everything stored before it. | One big transaction: blocks other writers, and a crash loses the whole batch. |
| **SQLite** (not Postgres) | Zero setup, one file, plenty fast for a few hundred articles a day. | Postgres: better for many concurrent writers or users, but it's a server to run. |
| **Never crash on one bad item** | Real-world feeds are messy: missing dates, 403s, PDFs, malformed XML. | Letting exceptions propagate: one broken outlet kills the whole digest. |
| **Measure data quality** | 99% of full-text articles have ≥500 characters. The fixes were driven by data (Phys.org made summary-only, videos and corrections skipped). | Assuming extraction works. |

---

## 4. Concepts and links

**RSS and feed parsing**
- [RSS 2.0 specification](https://www.rssboard.org/rss-specification) · [Atom (RFC 4287)](https://datatracker.ietf.org/doc/html/rfc4287)
- [feedparser documentation](https://feedparser.readthedocs.io/en/latest/): note the [bozo flag](https://feedparser.readthedocs.io/en/stable/bozo.html) for malformed feeds and [date parsing](https://feedparser.readthedocs.io/en/stable/date-parsing.html).

**Main-text extraction (boilerplate removal)**
- [trafilatura documentation](https://trafilatura.readthedocs.io/en/latest/), and its [evaluation against other extractors](https://trafilatura.readthedocs.io/en/latest/evaluation.html).
- The alternatives are newspaper3k, readability-lxml, goose3 and BeautifulSoup with hand-written rules. trafilatura is among the most accurate in benchmarks and needs no per-site rules.

**HTTP and politeness**
- [httpx: clients, timeouts, redirects](https://www.python-httpx.org/advanced/clients/)
- [robots.txt (RFC 9309)](https://www.rfc-editor.org/rfc/rfc9309.html) and Python's [`urllib.robotparser`](https://docs.python.org/3/library/urllib.robotparser.html). This is a known gap and a good "what I'd improve" answer.

**Deduplication and hashing**
- [URL normalization (Wikipedia)](https://en.wikipedia.org/wiki/URI_normalization)
- [SHA-256 / `hashlib`](https://docs.python.org/3/library/hashlib.html)
- Going further, *near*-duplicate detection uses [MinHash / locality-sensitive hashing](https://en.wikipedia.org/wiki/MinHash) and [SimHash](https://en.wikipedia.org/wiki/SimHash).

**Concurrency in Python**
- [`concurrent.futures.ThreadPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html)
- [The GIL explained (Real Python)](https://realpython.com/python-gil/): why threads still speed up I/O.
- [Python concurrency overview (Real Python)](https://realpython.com/python-concurrency/): threads vs asyncio vs multiprocessing.

**SQLite**
- [`sqlite3` module](https://docs.python.org/3/library/sqlite3.html), and the [thread-safety note on `check_same_thread`](https://docs.python.org/3/library/sqlite3.html#sqlite3.connect).
- [Write-Ahead Logging (WAL)](https://www.sqlite.org/wal.html): readers don't block the writer.
- [Appropriate uses of SQLite](https://www.sqlite.org/whentouse.html): when to move to a server database.

**Testing without the network**
- [`httpx.MockTransport`](https://www.python-httpx.org/advanced/transports/#mock-transports) · [pytest `tmp_path`](https://docs.pytest.org/en/stable/how-to/tmp_path.html) · [`monkeypatch`](https://docs.pytest.org/en/stable/how-to/monkeypatch.html) · [parametrize](https://docs.pytest.org/en/stable/how-to/parametrize.html)

---

## 5. Results (real data, 2026-12-01)
- 16 feeds in 3 topics, and the first run stored **343 articles in 24 s**.
- A **second run** found 316 known, 4 new and 0 duplicates, so dedupe works and re-runs are cheap.
- **99%** of articles from full-text sources have ≥500 characters. Three fixes got there:
  - **Phys.org** answers every bot with 403, so it's summary-only, and the bot is not disguised as a browser;
  - **video pages** were 20 of the 21 short texts, so they're now skipped;
  - **Nature correction notices** are skipped.
- **181 offline tests** at the end of M1: `httpx.MockTransport`, temporary DBs and a fixed `now`. A test caught a real bug: badly typed YAML raised `AttributeError` instead of `ValueError`.

## 6. Limitations and what I'd improve
- No `robots.txt` check, no per-domain rate limit, and no retry on transient errors.
- Boilerplate remains in some texts ("Related topics", newsletter footers, "Sponsored").
- Some list pages are very long (134k characters). Prompts must truncate.
- A content hash only catches *exact* duplicates. Near-duplicates (lightly edited syndication) would need MinHash.
- SQLite with a single writer is fine for one user, but multi-user writes would call for Postgres.

---

## 7. Quiz

Answer out loud, in about a minute each, before opening the answer.

**1. (Explain simply) What does the ingestion stage do, and why does the rest of Briefly depend on it?**
<details><summary>Answer</summary>

It reads the RSS feeds of 16 outlets every few hours, downloads each new article, keeps only the article body, and stores it once in a database. Everything after it (finding stories covered by several outlets, summarizing them, answering questions) works from that data. Duplicates would look like fake agreement between sources, and junk text would produce bad summaries.
</details>

**2. Where does the data come from? Is it scraping?**
<details><summary>Answer</summary>

From the outlets' **official RSS feeds**, plus full-text extraction of the article pages those feeds link to. It doesn't crawl or follow links. Requests use a clear User-Agent, each article is downloaded only once, and outlets that block bots (Phys.org) are kept summary-only instead of being worked around. A production system would add `robots.txt` checks, or use licensed news APIs.
</details>

**3. Why two layers of deduplication? Give an example each layer catches.**
<details><summary>Answer</summary>

1. **The normalized URL** catches the same article seen again on a later run, or the same link with tracking parameters (`?utm_source=rss`, `#comments`).
2. **The content hash** (title + first 1,000 characters) catches the *same text under a different URL*, such as a press release republished on two sites.

Hashing only the start of the text makes it robust to different footers.
</details>

**4. What is the difference between deduplication and clustering?**
<details><summary>Answer</summary>

Dedupe removes **copies of the same article**. Clustering groups **different articles about the same story**, for example the BBC and the Guardian each writing their own piece. Clustered articles must *not* be deduped, because comparing them is the point of the project.
</details>

**5. Why threads, given Python's GIL?**
<details><summary>Answer</summary>

Downloading is **I/O-bound**: most of the time is spent waiting for the network, and Python releases the GIL during blocking I/O, so threads really do wait in parallel. 343 articles took 24 s with 8 threads instead of about 6 minutes sequentially. The GIL only limits **CPU-bound** Python code; for that you'd use multiprocessing.
</details>

**6. Why do only the main thread's operations touch SQLite?**
<details><summary>Answer</summary>

A `sqlite3` connection must not be used from a thread other than the one that created it (`check_same_thread`). Workers only download and extract, and they return text. The main thread hashes and inserts the results as they complete (`as_completed`). SQLite also allows only one writer at a time, so parallel writes wouldn't help anyway.
</details>

**7. Why commit after each article instead of once at the end?**
<details><summary>Answer</summary>

A single transaction would hold SQLite's write lock for the whole run (about a minute), blocking the bot's own writes. A crash at article 300 would also lose the 299 before it. Per-article commits are cheap for a few hundred rows, and the next run simply skips what was already saved.
</details>

**8. What happens if one outlet starts returning errors or malformed XML?**
<details><summary>Answer</summary>

- `fetch_feed` catches the HTTP error and logs it, then returns `[]`.
- Malformed XML sets feedparser's `bozo` flag; it's logged, and whatever entries were recovered are kept.
- `extract_text` never raises (it returns `""`), and the article falls back to its feed summary.

The run continues with the other outlets, and the report shows the failure in its counts.
</details>

**9. How did you decide extraction was good enough?**
<details><summary>Answer</summary>

By measuring it. A SQL query per source computes the share of articles with ≥500 characters of text, and I read the start and end of sample texts. That found Phys.org blocking bots, video pages producing short texts, and correction notices. After the fixes: 99% of full-text articles have ≥500 characters.
</details>

**10. How do you test code that downloads web pages, without the network?**
<details><summary>Answer</summary>

`httpx.MockTransport` is a fake server: a function returns the responses I choose (200 with HTML, 404, a PDF, a connection error) for each URL. The real code runs against it. Databases live in pytest's `tmp_path`, and time-dependent functions take a fixed `now`. The suite is fast, deterministic and runs in CI.
</details>

**11. (Code) In `normalize_url`, why does `parse_qsl` use `keep_blank_values=True`?**
<details><summary>Answer</summary>

Some sites use flag parameters with no value (`?amp`). By default `parse_qsl` drops them, which could change the URL's meaning or merge two different pages. Keeping them makes normalization safe; only *known tracking* parameters are removed.
</details>

**12. (Code) `download_and_store` shuffles a copy of the candidate list. Why shuffle, and why a copy?**
<details><summary>Answer</summary>

Candidates come grouped feed by feed, so without shuffling, all 8 workers would hit the same site at once (e.g. 60 BBC Sport pages). That's impolite and risks rate limiting. Shuffling spreads requests across sites. It works on a **copy** (`random.sample`) so the caller's list isn't reordered as a side effect.
</details>

**13. Why SQLite and not Postgres? When would you switch?**
<details><summary>Answer</summary>

SQLite needs no setup or server and is a single file, which is plenty for one process writing a few hundred rows a day, and WAL lets readers work during writes. I'd switch to Postgres for several processes or servers writing concurrently, multi-user scale, or when I need features like full-text search across many users or managed backups.
</details>

**14. (Trade-off) The content hash uses title + the first 1,000 characters. What would go wrong with the full text, or with the title only?**
<details><summary>Answer</summary>

- **Full text:** syndicated copies often differ only in footers ("Read more on…", related links), so the hashes would differ and duplicates would slip through.
- **Title only:** two different articles with the same generic title ("Live: Premier League scores") would be wrongly treated as duplicates and one would be dropped.

Title + start of the text is the balance.
</details>

**15. What would you improve in ingestion with more time?**
<details><summary>Answer</summary>

- `robots.txt` checks and per-domain rate limits;
- retries with backoff for transient errors;
- boilerplate cleanup for known footers;
- near-duplicate detection (MinHash);
- monitoring and alerts when a source's success rate drops;
- for multi-user scale, Postgres and a job queue.
</details>
