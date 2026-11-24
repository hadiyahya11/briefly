"""SQLite storage for articles (later milestones add clusters, digests and chat history).

Design notes:

* **One file, stdlib only.** The volume (a few hundred articles a day) is tiny,
  so ``sqlite3`` is enough; the database lives at ``config.DB_PATH``.
* **Connections are passed in explicitly.** Every helper takes a ``conn``
  argument instead of using a global, so tests can use a temporary database and
  each thread can own its own connection. sqlite3 connections must not be
  shared across threads, so keep downloads in worker threads and writes in
  the main thread.
* **Dedupe happens in two layers.** ``url`` is UNIQUE, which catches the same
  link seen again on a later run. ``content_hash`` catches the same article
  republished under a different URL (syndication, tracking redirects); it is
  indexed and checked with ``content_exists``.
* **Timestamps are ISO-8601 strings in UTC** (e.g. ``2026-10-18T14:03:00+00:00``).
  Strings in one fixed format sort and compare correctly in SQL, so
  ``WHERE published_at >= ?`` works for the clustering window.

Typical use:
    >>> conn = connect()
    >>> init_db(conn)
    >>> with conn:  # commits on success, rolls back on exception
    ...     insert_article(conn, url=..., topic="ai", ...)
"""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from briefly import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id            INTEGER PRIMARY KEY,
    url           TEXT    NOT NULL UNIQUE,   -- normalized URL (no utm_*, no #fragment)
    content_hash  TEXT    NOT NULL,          -- sha256 of normalized title + start of text
    topic         TEXT    NOT NULL,          -- topic key from sources.yaml
    source        TEXT    NOT NULL,          -- outlet name from sources.yaml
    title         TEXT    NOT NULL,
    summary       TEXT    NOT NULL DEFAULT '', -- the feed's own summary (fallback text)
    text          TEXT    NOT NULL DEFAULT '', -- full text extracted by trafilatura
    published_at  TEXT    NOT NULL,          -- ISO-8601 UTC
    fetched_at    TEXT    NOT NULL,          -- ISO-8601 UTC
    embedded      INTEGER NOT NULL DEFAULT 0 -- 1 once indexed in Qdrant (Milestone 2)
);

-- clustering reads "articles of topic X published since T"
CREATE INDEX IF NOT EXISTS idx_articles_topic_published ON articles (topic, published_at);
CREATE INDEX IF NOT EXISTS idx_articles_content_hash ON articles (content_hash);
CREATE INDEX IF NOT EXISTS idx_articles_embedded ON articles (embedded);
"""


def connect(path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open (creating if needed) the database and return a configured connection.

    * ``row_factory = sqlite3.Row`` lets you read columns by name: ``row["title"]``.
    * WAL journal mode lets the bot read while an ingestion run is writing.
    * Foreign keys are off by default in SQLite; they're enabled for the tables
      that later milestones add.

    Note: ``with conn:`` only commits or rolls back. It does not close the
    connection; call ``conn.close()`` when you're done.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they don't exist. Safe to call on every start."""
    conn.executescript(SCHEMA)


def to_utc_iso(dt: datetime) -> str:
    """Convert a datetime to the ISO-8601 UTC string format stored in the DB.

    Raises:
        ValueError: for naive datetimes (no tzinfo), because their timezone is
            ambiguous. Create them with ``datetime.now(timezone.utc)`` or
            attach ``tzinfo=timezone.utc``.
    """
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime {dt!r}: attach a timezone (e.g. timezone.utc)")
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def url_exists(conn: sqlite3.Connection, url: str) -> bool:
    """True if this (normalized) URL is already stored.

    Call this **before** downloading a page: skipping known URLs is what makes
    a repeat ingestion run fast.
    """
    return conn.execute("SELECT 1 FROM articles WHERE url = ?", (url,)).fetchone() is not None


def content_exists(conn: sqlite3.Connection, content_hash: str) -> bool:
    """True if an article with the same content is already stored (under any URL)."""
    row = conn.execute("SELECT 1 FROM articles WHERE content_hash = ?", (content_hash,)).fetchone()
    return row is not None


def insert_article(
    conn: sqlite3.Connection,
    *,
    url: str,
    content_hash: str,
    topic: str,
    source: str,
    title: str,
    published_at: datetime,
    summary: str = "",
    text: str = "",
    fetched_at: datetime | None = None,
) -> bool:
    """Insert one article; return True if it was new, False if it was a duplicate.

    Duplicates (same URL, or same ``content_hash``) are skipped silently, so
    this is safe to call for every feed entry on every run.

    Arguments are keyword-only so a call site can't swap e.g. ``title`` and
    ``summary`` by position. Datetimes must be timezone-aware; ``fetched_at``
    defaults to now.

    The caller controls the transaction: wrap a batch of inserts in
    ``with conn:`` so they commit together.
    """
    if content_exists(conn, content_hash):
        return False
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO articles
            (url, content_hash, topic, source, title, summary, text, published_at, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            url,
            content_hash,
            topic,
            source,
            title,
            summary,
            text,
            to_utc_iso(published_at),
            to_utc_iso(fetched_at or datetime.now(timezone.utc)),
        ),
    )
    # INSERT OR IGNORE affects 0 rows when the UNIQUE(url) constraint is hit
    return cursor.rowcount == 1


def count_articles(conn: sqlite3.Connection) -> dict[str, int]:
    """Article counts per topic, e.g. ``{"ai": 120, "science": 85}``. Handy for summaries."""
    rows = conn.execute("SELECT topic, COUNT(*) AS n FROM articles GROUP BY topic ORDER BY topic")
    return {row["topic"]: row["n"] for row in rows}
