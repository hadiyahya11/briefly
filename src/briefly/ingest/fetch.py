"""Fetch RSS feeds, extract full text and store new articles.

For every feed in sources.yaml: list its entries, skip the ones already stored,
download and extract the new ones in parallel, then insert them and report counts.
"""
import hashlib
import html
import logging
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx
import trafilatura

from briefly import db
from briefly.sources import Feed, Topic, load_sources

# Software practice: log events with a message instead of using print()
logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 15
MAX_WORKERS = 8
USER_AGENT = "Briefly/0.1 (news digest bot)"
HASH_PREFIX_LEN = 1000
MAX_ENTRY_AGE = timedelta(days=3)  # older feed items are useless for a daily digest
MAX_PAGE_BYTES = 5_000_000  # skip huge pages; real articles are a few hundred KB
MIN_TEXT_CHARS = 500  # below this, extraction probably missed the article (paywall, video page)

_HTML_TAG = re.compile(r"<[^>]+>")

# entries that are never worth a story: video clips (no text to summarize) and
# journal correction notices (Nature's feed mixes them in with its news)
SKIP_URL_SEGMENTS = frozenset({"video", "videos"})
SKIP_TITLE_PREFIXES = ("author correction:", "publisher correction:", "retraction note:")

# query parameters that only track the click and never change the page
TRACKING_PARAM_PREFIXES = ("utm_", "at_")  # at_* is BBC's tracking
TRACKING_PARAMS = frozenset({"fbclid", "gclid", "ref", "ref_src", "cmpid", "ocid"})


def make_client() -> httpx.Client:
    """One HTTP client for the whole run: reuses connections and sends our User-Agent.

    Use it as a context manager so it's closed at the end:
        with make_client() as client:
            entries = fetch_feed(client, feed)
    """
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT_SECONDS,
        follow_redirects=True,
    )


def _is_tracking_param(key: str) -> bool:
    key = key.lower()
    return key in TRACKING_PARAMS or key.startswith(TRACKING_PARAM_PREFIXES)


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` so the same article always maps to one string.

    Lowercases the scheme and host (paths can be case-sensitive, so they're kept),
    drops tracking query parameters and the #fragment, and strips a trailing slash.

    >>> normalize_url("https://Example.com/a/?utm_source=x&id=3#top")
    'https://example.com/a?id=3'
    """
    parts = urlsplit(url.strip())
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def _normalize_text(s: str) -> str:
    """Lowercase and collapse all runs of whitespace into single spaces."""
    return " ".join(s.lower().split())


def content_hash(title: str, text: str) -> str:
    """Fingerprint an article by its normalized title and the start of its text.

    Case and whitespace differences don't change the hash, and only the first
    ``HASH_PREFIX_LEN`` characters of text count (syndicated copies often differ
    only in their footers). Pass the feed summary as ``text`` when extraction failed.
    """
    normalized = _normalize_text(title) + "\n" + _normalize_text(text)[:HASH_PREFIX_LEN]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def fetch_feed(client: httpx.Client, feed: Feed) -> list:
    """Download one feed and return its entries (feedparser objects).

    Never raises: a feed that can't be downloaded is logged and gives ``[]``,
    so one broken outlet doesn't stop the whole run.
    """
    try:
        response = client.get(feed.url)
        response.raise_for_status()  # a 404/500 page would otherwise "parse" into 0 entries
    except httpx.HTTPError as exc:
        logger.warning("feed %s (%s) failed: %s", feed.name, feed.url, exc)
        return []

    parsed = feedparser.parse(response.content)
    if parsed.bozo:
        # malformed XML; feedparser is lenient, so keep whatever entries it recovered
        logger.warning(
            "feed %s is malformed (%s), got %d entries",
            feed.name, parsed.get("bozo_exception"), len(parsed.entries),
        )
    return parsed.entries


def extract_text(client: httpx.Client, url: str) -> str:
    """Download an article page and return its main text (no menus, ads, cookie banners).

    Never raises: on any failure (HTTP error, non-HTML content, page too big,
    nothing extracted) it logs and returns ``""``, and the caller falls back to
    the feed summary.

    Runs in worker threads, so it must not touch the sqlite3 connection.
    """
    try:
        response = client.get(url)
        response.raise_for_status()  # 404/403/500 pages become exceptions
    except httpx.HTTPError as exc:
        logger.warning("article %s failed: %s", url, exc)
        return ""

    # Hacker News often links to PDFs, images or videos; "html" also matches application/xhtml+xml
    content_type = response.headers.get("content-type", "").lower()
    if "html" not in content_type:
        logger.debug("article %s skipped: not HTML (%s)", url, content_type)
        return ""
    if len(response.content) > MAX_PAGE_BYTES:
        logger.debug("article %s skipped: too big (%d bytes)", url, len(response.content))
        return ""

    try:
        # bytes, not response.text: trafilatura detects the page's encoding from the HTML itself
        text = trafilatura.extract(
            response.content,
            url=url,
            include_comments=False,
            include_tables=False,
        )
    except Exception as exc:  # malformed HTML can make the parser raise; keep the "never raises" promise
        logger.warning("article %s extraction failed: %s", url, exc)
        return ""

    if not text:
        logger.debug("article %s: nothing extracted", url)
        return ""
    return text.strip()


@dataclass(frozen=True)
class Candidate:
    """A feed entry that may become an article, before its page is downloaded."""

    topic: str
    source: str
    url: str  # already normalized
    title: str
    summary: str  # plain text, HTML stripped
    published_at: datetime  # timezone-aware UTC
    full_text: bool = True  # False: don't download the page, keep the summary only


def clean_html(s: str) -> str:
    """Turn a feed summary's HTML into plain text: drop tags, decode entities, collapse spaces."""
    return " ".join(html.unescape(_HTML_TAG.sub(" ", s)).split())


def _entry_published_at(entry, now: datetime) -> datetime:
    """The entry's publication time in UTC, or ``now`` if missing.

    feedparser gives ``*_parsed`` dates as ``time.struct_time`` already converted
    to UTC. Future dates (wrong feed clocks) are clamped to ``now``.
    """
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed is None:
        return now
    return min(datetime(*parsed[:6], tzinfo=timezone.utc), now)


def _is_unwanted(url: str, title: str) -> bool:
    """True for video pages and correction notices (see ``SKIP_*`` above)."""
    if SKIP_URL_SEGMENTS.intersection(urlsplit(url).path.lower().split("/")):
        return True
    return title.lower().startswith(SKIP_TITLE_PREFIXES)


def create_candidate(
    entry, topic: str, source: str, now: datetime | None = None, full_text: bool = True
) -> Candidate | None:
    """Build a ``Candidate`` from a feedparser entry, or return None to skip it.

    Entries are skipped when they have no link or title, are older than
    ``MAX_ENTRY_AGE``, or are video pages / correction notices. ``now`` can be
    passed by tests to get stable results; ``full_text`` comes from the feed.
    """
    now = now or datetime.now(timezone.utc)
    link = (entry.get("link") or "").strip()
    title = " ".join((entry.get("title") or "").split())
    if not link or not title or _is_unwanted(link, title):
        return None

    published_at = _entry_published_at(entry, now)
    if now - published_at > MAX_ENTRY_AGE:
        return None

    return Candidate(
        topic=topic,
        source=source,
        url=normalize_url(link),
        title=title,
        summary=clean_html(entry.get("summary") or ""),
        published_at=published_at,
        full_text=full_text,
    )


# per (topic, source) counters, e.g. stats[("ai", "BBC News")]["known"] == 12
Stats = defaultdict[tuple[str, str], Counter]


def collect_candidates(
    client: httpx.Client, conn: sqlite3.Connection, topics: list[Topic]
) -> tuple[list[Candidate], Stats]:
    """Read every feed and return the entries worth downloading, plus counts.

    An entry is dropped when it's invalid or too old (``create_candidate``
    returns None), when its URL is already in the database, or when another
    feed already produced the same URL in this run (the first topic wins).

    Runs in the main thread: it reads the database, and sqlite3 connections
    must not be shared across threads.
    """
    candidates: list[Candidate] = []
    seen_urls: set[str] = set()  # local, so each run starts empty
    stats: Stats = defaultdict(Counter)

    for topic in topics:
        for feed in topic.feeds:
            counts = stats[(topic.key, feed.name)]
            for entry in fetch_feed(client, feed):
                counts["entries"] += 1
                candidate = create_candidate(
                    entry, topic=topic.key, source=feed.name, full_text=feed.full_text
                )
                if candidate is None:
                    counts["skipped_old_or_invalid"] += 1
                elif candidate.url in seen_urls or db.url_exists(conn, candidate.url):
                    counts["known"] += 1
                else:
                    seen_urls.add(candidate.url)
                    candidates.append(candidate)
                    counts["to_download"] += 1

    return candidates, stats


def store_article(conn: sqlite3.Connection, candidate: Candidate, text: str) -> bool:
    """Insert one downloaded article; return True if it was new, False if a duplicate.

    ``text`` is what ``extract_text`` returned, possibly ``""``. It's stored as
    is, so real full text stays distinguishable from a fallback; the hash uses
    the feed summary when there's no text.

    Runs in the main thread: it uses the sqlite3 connection, which must not be
    shared across threads. Each article commits on its own, so a long run never
    holds the write lock and a crash keeps everything stored before it.
    """
    with conn:
        return db.insert_article(
            conn,
            url=candidate.url,
            content_hash=content_hash(candidate.title, text or candidate.summary),
            topic=candidate.topic,
            source=candidate.source,
            title=candidate.title,
            summary=candidate.summary,
            text=text,
            published_at=candidate.published_at,
        )


def download_and_store(
    client: httpx.Client, conn: sqlite3.Connection, candidates: list[Candidate], stats: Stats
) -> None:
    """Download all candidates' pages in parallel and store each article.

    Worker threads only run ``extract_text`` (network and parsing). Results are
    handled here, in the main thread, as they complete: ``store_article`` writes
    to SQLite and ``stats`` gets per-(topic, source) counts for ``new``,
    ``duplicate``, ``no_text`` and ``short_text``.

    Candidates from ``full_text: false`` feeds aren't downloaded: they're stored
    right away with the summary only and counted as ``summary_only``.
    """
    to_download = [c for c in candidates if c.full_text]
    for candidate in candidates:
        if not candidate.full_text:
            counts = stats[(candidate.topic, candidate.source)]
            counts["summary_only"] += 1
            counts["new" if store_article(conn, candidate, "") else "duplicate"] += 1

    # spread requests across outlets instead of hitting one site with every worker;
    # shuffle a copy so the caller's list isn't reordered
    candidates = random.sample(to_download, k=len(to_download))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_to_candidate = {
            pool.submit(extract_text, client, candidate.url): candidate for candidate in candidates
        }
        for done, future in enumerate(as_completed(future_to_candidate), start=1):
            candidate = future_to_candidate[future]
            try:
                text = future.result()
            except Exception:  # extract_text shouldn't raise; don't let a bug stop the run
                logger.exception("article %s: unexpected error", candidate.url)
                text = ""

            counts = stats[(candidate.topic, candidate.source)]
            if not text:
                counts["no_text"] += 1
            elif len(text) < MIN_TEXT_CHARS:
                counts["short_text"] += 1

            counts["new" if store_article(conn, candidate, text) else "duplicate"] += 1

            if done % 50 == 0:
                logger.info("%d/%d articles processed", done, len(candidates))


def ingest_all(conn: sqlite3.Connection, topics: list[Topic] | None = None) -> Stats:
    """Run one full ingestion: read every feed, download new articles, store them.

    This is the module's entry point (used by ``python -m briefly.ingest`` and,
    later, the bot's scheduled job). ``topics`` defaults to everything in
    sources.yaml; pass a subset to ingest only some topics.

    Must run in the thread that created ``conn``: sqlite3 connections can't be
    shared across threads.

    Returns per-(topic, source) counts; see ``collect_candidates`` and
    ``download_and_store`` for the keys.
    """
    if topics is None:
        topics = load_sources()

    start = time.perf_counter()
    with make_client() as client:
        candidates, stats = collect_candidates(client, conn, topics)
        logger.info("%d new candidates to download", len(candidates))
        download_and_store(client, conn, candidates, stats)

    totals = sum(stats.values(), Counter())  # add the per-source counters together
    logger.info(
        "ingestion done in %.1f s: %d new, %d duplicates, %d without text",
        time.perf_counter() - start, totals["new"], totals["duplicate"], totals["no_text"],
    )
    return stats
