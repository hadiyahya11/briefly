"""SQLite storage: articles, digests, the Telegram messages that show their stories, chats about them, users.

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
import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Literal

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

-- Milestone 3: one digest per topic and run, its stories, and each story's articles.
CREATE TABLE IF NOT EXISTS digests (
    id          INTEGER PRIMARY KEY,
    topic       TEXT    NOT NULL,
    created_at  TEXT    NOT NULL,            -- ISO-8601 UTC
    model       TEXT    NOT NULL             -- LLM that wrote it (may be a fallback model)
);
CREATE INDEX IF NOT EXISTS idx_digests_topic_created ON digests (topic, created_at);

CREATE TABLE IF NOT EXISTS digest_stories (
    id                INTEGER PRIMARY KEY,   -- the bot maps Telegram messages to this id (M4)
    digest_id         INTEGER NOT NULL REFERENCES digests (id) ON DELETE CASCADE,
    rank              INTEGER NOT NULL,      -- 1 = top story
    headline          TEXT    NOT NULL,
    summary           TEXT    NOT NULL,
    agreements_json   TEXT    NOT NULL DEFAULT '[]',  -- JSON list of strings
    differences_json  TEXT    NOT NULL DEFAULT '[]',  -- JSON list of strings
    UNIQUE (digest_id, rank)
);

-- Every article of the story's cluster (the chat answers from all of them);
-- cited = 1 for those the LLM said it used (shown as the story's sources).
CREATE TABLE IF NOT EXISTS digest_story_articles (
    story_id    INTEGER NOT NULL REFERENCES digest_stories (id) ON DELETE CASCADE,
    article_id  INTEGER NOT NULL REFERENCES articles (id) ON DELETE CASCADE,
    cited       INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (story_id, article_id)
);

-- Milestone 4: which Telegram message belongs to which story, so a reply to
-- it can be answered from that story's articles: the digest's story messages
-- and the bot's chat answers about the story (so a reply to an answer
-- continues the same thread). Message ids are only unique within a chat,
-- hence the composite key.
CREATE TABLE IF NOT EXISTS story_messages (
    chat_id     INTEGER NOT NULL,
    message_id  INTEGER NOT NULL,
    story_id    INTEGER NOT NULL REFERENCES digest_stories (id) ON DELETE CASCADE,
    sent_at     TEXT    NOT NULL,            -- ISO-8601 UTC
    PRIMARY KEY (chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_story_messages_story ON story_messages (story_id);

-- Milestone 4: the conversation about a story in a chat (questions and the
-- bot's answers), sent back to the LLM as history for follow-up questions.
-- message_id is the Telegram message of the turn (the first part of a split
-- answer), kept for debugging; replies are mapped through story_messages.
CREATE TABLE IF NOT EXISTS chat_turns (
    id          INTEGER PRIMARY KEY,
    chat_id     INTEGER NOT NULL,
    story_id    INTEGER NOT NULL REFERENCES digest_stories (id) ON DELETE CASCADE,
    role        TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    text        TEXT    NOT NULL,
    message_id  INTEGER,
    created_at  TEXT    NOT NULL             -- ISO-8601 UTC
);
CREATE INDEX IF NOT EXISTS idx_chat_turns_chat_story ON chat_turns (chat_id, story_id, id);

-- Milestone 6: the bot's users, one per private chat (chat id = user id).
-- topics: JSON list of topic keys, NULL = not chosen yet (config.DEFAULT_TOPICS).
-- active = 0: Telegram refused a message (the user blocked the bot); their
-- next message sets it back to 1. paused = 1: the user asked for no daily
-- digest (/pause); unrelated to active. digest_time / timezone: when the
-- daily digest is due (NULL = DIGEST_SEND_TIME / DIGEST_TIMEZONE).
-- last_digest_on: the user's local date of the last scheduled delivery, so
-- a day is delivered once (restarts included). stories: how many stories
-- per topic the user gets (/stories; NULL = STORIES_PER_TOPIC). No names or
-- usernames. paused, last_digest_on and stories came after the table
-- shipped: MIGRATIONS adds them to an older database.
CREATE TABLE IF NOT EXISTS users (
    chat_id         INTEGER PRIMARY KEY,
    created_at      TEXT    NOT NULL,        -- ISO-8601 UTC
    last_seen_at    TEXT    NOT NULL,        -- ISO-8601 UTC, refreshed at most every USER_SEEN_UPDATE_MINUTES
    topics          TEXT,
    active          INTEGER NOT NULL DEFAULT 1,
    is_admin        INTEGER NOT NULL DEFAULT 0,
    digest_time     TEXT,                    -- "HH:MM", local time in the user's timezone
    timezone        TEXT,                    -- IANA name, e.g. "Europe/London"
    paused          INTEGER NOT NULL DEFAULT 0,
    last_digest_on  TEXT,                    -- "YYYY-MM-DD", the user's local date
    stories         INTEGER                  -- stories per topic, NULL = the default
);

-- Milestone 6: fair-use counters, one row per chat and server day
-- (DIGEST_TIMEZONE), incremented with an UPSERT. questions: answers started;
-- web_searches: searches that actually ran for this chat; llm_calls: chat LLM
-- calls (1 per question, 2 with a web search; retries inside a call don't
-- count). Not linked to users by a foreign key: an admin's questions count
-- even before sync_admins, and /forget deletes the rows explicitly.
CREATE TABLE IF NOT EXISTS usage (
    chat_id       INTEGER NOT NULL,
    day           TEXT    NOT NULL,          -- "YYYY-MM-DD", the server's day
    questions     INTEGER NOT NULL DEFAULT 0,
    web_searches  INTEGER NOT NULL DEFAULT 0,
    llm_calls     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (chat_id, day)
);
CREATE INDEX IF NOT EXISTS idx_usage_day ON usage (day);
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


# Columns added to a table after it first shipped: ``CREATE TABLE IF NOT
# EXISTS`` leaves an existing table as it is, so ``init_db`` adds these to an
# older database. Only add columns that are nullable or have a DEFAULT
# (SQLite's ``ADD COLUMN`` can't fill existing rows otherwise).
MIGRATIONS: dict[str, dict[str, str]] = {
    "users": {
        "paused": "INTEGER NOT NULL DEFAULT 0",
        "last_digest_on": "TEXT",
        "stories": "INTEGER",
    },
}


def init_db(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Create tables and indexes if they don't exist, then add missing columns. Safe to call on every start.

    Returns the columns the migration added, per table (empty on a new or
    up-to-date database), so a caller can run a one-time data fix only when
    the column it depends on has just appeared.
    """
    conn.executescript(SCHEMA)
    added = {table: add_missing_columns(conn, table, columns) for table, columns in MIGRATIONS.items()}
    return {table: names for table, names in added.items() if names}


def add_missing_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> list[str]:
    """``ALTER TABLE ... ADD COLUMN`` for each column ``table`` lacks; return the names added. Commits.

    A tiny idempotent migration: ``PRAGMA table_info`` lists the existing
    columns, so a second run adds nothing. Table and column names can't be
    ``?`` parameters (they're identifiers, not values), so they're formatted
    into the SQL: only pass names from code (``MIGRATIONS``), never user input.
    """
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    added = [name for name in columns if name not in existing]
    with conn:
        for name in added:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {columns[name]}")
    return added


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


def articles_to_embed(conn: sqlite3.Connection, limit: int | None = None) -> list[sqlite3.Row]:
    """Articles not yet indexed in Qdrant (``embedded = 0``), oldest id first.

    Returns only the columns indexing needs: id, title, text, summary, topic,
    source, published_at. ``limit`` lets the indexer work in batches; the
    ``idx_articles_embedded`` index keeps the lookup fast.
    """
    query = """
        SELECT id, title, text, summary, topic, source, published_at
        FROM articles WHERE embedded = 0 ORDER BY id
    """
    if limit is None:
        return conn.execute(query).fetchall()
    # LIMIT as a ? parameter, never formatted into the SQL string
    return conn.execute(query + " LIMIT ?", (limit,)).fetchall()


def mark_embedded(conn: sqlite3.Connection, ids: Iterable[int]) -> None:
    """Set ``embedded = 1`` for these article ids, once they're in Qdrant.

    Like ``insert_article``, this doesn't commit: wrap the call in ``with conn:``.
    """
    # executemany runs the statement once per parameter tuple
    conn.executemany("UPDATE articles SET embedded = 1 WHERE id = ?", ((i,) for i in ids))


def articles_in_window(conn: sqlite3.Connection, topic: str, since: datetime) -> list[sqlite3.Row]:
    """Articles of ``topic`` published at or after ``since``, oldest first.

    ``since`` must be timezone-aware; it's converted with ``to_utc_iso``, and
    since dates are stored as ISO-8601 UTC strings, string comparison in SQL
    gives the right order. Used by clustering over the last
    ``CLUSTER_WINDOW_HOURS``. ``id`` breaks ties between articles published
    at the same second, so the row order (and with it agglomerative
    clustering, whose merges depend on input order on equal distances) is
    deterministic.
    """
    return conn.execute(
        "SELECT * FROM articles WHERE topic = ? AND published_at >= ? ORDER BY published_at, id",
        (topic, to_utc_iso(since)),
    ).fetchall()


def get_articles(conn: sqlite3.Connection, ids: Iterable[int]) -> list[sqlite3.Row]:
    """Full article rows for ``ids``, in the order given; unknown ids are skipped.

    ``WHERE id IN (...)`` returns rows in any order, so they're re-ordered to
    follow ``ids`` (e.g. a ranked search result).
    """
    ids = list(ids)  # iterated several times below; a generator would be used up after the first
    if not ids:
        return []  # "IN ()" is a SQL syntax error
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(f"SELECT * FROM articles WHERE id IN ({placeholders})", ids).fetchall()
    rows_by_id = {row["id"]: row for row in rows}
    return [rows_by_id[i] for i in ids if i in rows_by_id]


def reset_embedded(conn: sqlite3.Connection) -> int:
    """Set ``embedded = 0`` on every article so the next indexing run redoes them all.

    Returns the number of rows updated. Doesn't commit: wrap it in ``with conn:``.
    """
    return conn.execute("UPDATE articles SET embedded = 0").rowcount


def count_embedded(conn: sqlite3.Connection) -> int:
    """Number of articles marked as indexed (``embedded = 1``).

    Compared with the Qdrant point count to detect the two stores drifting apart.
    """
    return conn.execute("SELECT COUNT(*) FROM articles WHERE embedded = 1").fetchone()[0]


# --- digests (Milestone 3) -------------------------------------------------


@dataclass(frozen=True)
class StoredStory:
    """One story of a saved digest, as read back from SQLite.

    ``article_ids`` is the whole cluster (in cluster order); ``cited_ids`` the
    subset the LLM based its summary on.
    """

    id: int
    rank: int
    headline: str
    summary: str
    agreements: tuple[str, ...]
    differences: tuple[str, ...]
    article_ids: tuple[int, ...]
    cited_ids: tuple[int, ...]


@dataclass(frozen=True)
class StoredDigest:
    """A saved digest with its stories in rank order."""

    id: int
    topic: str
    created_at: datetime
    model: str
    stories: tuple[StoredStory, ...]


def insert_digest(conn: sqlite3.Connection, *, topic: str, created_at: datetime, model: str) -> int:
    """Insert a digest header row and return its id. Doesn't commit.

    Call it and the ``insert_digest_story`` calls inside one ``with conn:`` so
    a digest is saved whole or not at all.
    """
    cursor = conn.execute(
        "INSERT INTO digests (topic, created_at, model) VALUES (?, ?, ?)",
        (topic, to_utc_iso(created_at), model),
    )
    return cursor.lastrowid


def insert_digest_story(
    conn: sqlite3.Connection,
    *,
    digest_id: int,
    rank: int,
    headline: str,
    summary: str,
    agreements: Sequence[str],
    differences: Sequence[str],
    article_ids: Sequence[int],
    cited_ids: Iterable[int],
) -> int:
    """Insert one story and its article links; return the story id. Doesn't commit.

    ``article_ids`` are all the cluster's articles; those also in ``cited_ids``
    get ``cited = 1``. Agreements/differences are stored as JSON lists: they
    are only ever read back whole, so separate tables would add joins for nothing.
    """
    cursor = conn.execute(
        """
        INSERT INTO digest_stories
            (digest_id, rank, headline, summary, agreements_json, differences_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (digest_id, rank, headline, summary, json.dumps(list(agreements)), json.dumps(list(differences))),
    )
    story_id = cursor.lastrowid
    cited = set(cited_ids)
    conn.executemany(
        "INSERT OR IGNORE INTO digest_story_articles (story_id, article_id, cited) VALUES (?, ?, ?)",
        ((story_id, article_id, int(article_id in cited)) for article_id in dict.fromkeys(article_ids)),
    )
    return story_id


def _load_stories(conn: sqlite3.Connection, digest_id: int) -> tuple[StoredStory, ...]:
    """The stories of one digest in rank order, each with its article ids (cluster order)."""
    story_rows = conn.execute(
        "SELECT * FROM digest_stories WHERE digest_id = ? ORDER BY rank", (digest_id,)
    ).fetchall()
    links: dict[int, list[sqlite3.Row]] = {row["id"]: [] for row in story_rows}
    for link in conn.execute(
        """
        SELECT dsa.story_id, dsa.article_id, dsa.cited
        FROM digest_story_articles AS dsa
        JOIN digest_stories AS ds ON ds.id = dsa.story_id
        WHERE ds.digest_id = ?
        ORDER BY dsa.rowid
        """,
        (digest_id,),
    ):
        links[link["story_id"]].append(link)
    return tuple(
        StoredStory(
            id=row["id"],
            rank=row["rank"],
            headline=row["headline"],
            summary=row["summary"],
            agreements=tuple(json.loads(row["agreements_json"])),
            differences=tuple(json.loads(row["differences_json"])),
            article_ids=tuple(link["article_id"] for link in links[row["id"]]),
            cited_ids=tuple(link["article_id"] for link in links[row["id"]] if link["cited"]),
        )
        for row in story_rows
    )


def _load_digest(conn: sqlite3.Connection, head: sqlite3.Row | None) -> StoredDigest | None:
    """A ``StoredDigest`` from its ``digests`` row (None stays None)."""
    if head is None:
        return None
    return StoredDigest(
        id=head["id"],
        topic=head["topic"],
        created_at=datetime.fromisoformat(head["created_at"]),
        model=head["model"],
        stories=_load_stories(conn, head["id"]),
    )


def get_latest_digest(conn: sqlite3.Connection, topic: str) -> StoredDigest | None:
    """The most recent digest of ``topic`` with its stories and article ids, or None.

    "Most recent" is by ``created_at``, then by id (two digests in the same
    second: the later insert wins).
    """
    head = conn.execute(
        "SELECT * FROM digests WHERE topic = ? ORDER BY created_at DESC, id DESC LIMIT 1",
        (topic,),
    ).fetchone()
    return _load_digest(conn, head)


def local_day_bounds(day: date, tz: tzinfo) -> tuple[datetime, datetime]:
    """``[start, end)`` of the calendar ``day`` in ``tz``, as aware UTC datetimes.

    Built from local midnights rather than "start + 24 h", so the 23 h and
    25 h days of a DST change are handled by ``zoneinfo``.
    """
    start = datetime.combine(day, time(0), tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time(0), tzinfo=tz)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def get_digest_for_day(conn: sqlite3.Connection, topic: str, day: date, tz: tzinfo) -> StoredDigest | None:
    """The latest digest of ``topic`` created during the local calendar ``day`` in ``tz``, or None.

    The bot uses it to answer "was today's digest already built?": the day is
    the user's (``DIGEST_TIMEZONE``), not UTC, so a digest built at 00:30 in
    Paris counts for that Paris day even though it's still the previous day in
    UTC. ``created_at`` strings are UTC ISO-8601, so the range compares as text.
    """
    start, end = local_day_bounds(day, tz)
    head = conn.execute(
        """
        SELECT * FROM digests
        WHERE topic = ? AND created_at >= ? AND created_at < ?
        ORDER BY created_at DESC, id DESC LIMIT 1
        """,
        (topic, to_utc_iso(start), to_utc_iso(end)),
    ).fetchone()
    return _load_digest(conn, head)


# --- Telegram story messages (Milestone 4) ---------------------------------


@dataclass(frozen=True)
class SentStory:
    """The story a Telegram message shows, with what a chat about it needs.

    ``story.article_ids`` is the whole cluster (the chat answers from all of
    it), ``story.cited_ids`` the sources shown; ``topic`` scopes the archive
    search, and ``digest_created_at`` dates the story. ``message_id`` is the
    message the story was found through (None for a plain-text follow-up
    whose last turn has no recorded message).
    """

    chat_id: int
    message_id: int | None
    topic: str
    digest_id: int
    digest_created_at: datetime
    story: StoredStory


def save_story_message(
    conn: sqlite3.Connection, *, chat_id: int, message_id: int, story_id: int, sent_at: datetime
) -> None:
    """Record that ``message_id`` in ``chat_id`` belongs to ``story_id``. Doesn't commit.

    Used for the digest's story messages and for the bot's chat answers about
    a story, so a reply to either maps back to the story. A long message split
    in several parts is recorded once per part, so replying to any part works.
    ``INSERT OR REPLACE``: message ids are unique within a chat, so a repeat
    can only be the same message recorded again.
    """
    conn.execute(
        "INSERT OR REPLACE INTO story_messages (chat_id, message_id, story_id, sent_at) VALUES (?, ?, ?, ?)",
        (chat_id, message_id, story_id, to_utc_iso(sent_at)),
    )


def get_story_for_message(conn: sqlite3.Connection, chat_id: int, message_id: int) -> SentStory | None:
    """The story shown by ``message_id`` in ``chat_id``, with its cluster's article ids; None if unknown.

    None means the message isn't a story message (a header, a help text, or
    one sent before the bot recorded messages).
    """
    row = conn.execute(
        "SELECT story_id FROM story_messages WHERE chat_id = ? AND message_id = ?", (chat_id, message_id)
    ).fetchone()
    if row is None:
        return None
    return _sent_story(conn, row["story_id"], chat_id=chat_id, message_id=message_id)


def _sent_story(conn: sqlite3.Connection, story_id: int, *, chat_id: int, message_id: int) -> SentStory | None:
    """A ``SentStory`` for ``story_id`` (with its digest's topic and date), or None if the story is gone."""
    row = conn.execute(
        """
        SELECT d.id AS digest_id, d.topic, d.created_at
        FROM digest_stories AS ds JOIN digests AS d ON d.id = ds.digest_id
        WHERE ds.id = ?
        """,
        (story_id,),
    ).fetchone()
    if row is None:
        return None
    story = next(s for s in _load_stories(conn, row["digest_id"]) if s.id == story_id)
    return SentStory(
        chat_id=chat_id,
        message_id=message_id,
        topic=row["topic"],
        digest_id=row["digest_id"],
        digest_created_at=datetime.fromisoformat(row["created_at"]),
        story=story,
    )


# --- chat about a story (Milestone 4) --------------------------------------

ChatRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatTurn:
    """One message of the conversation about a story: the user's question or the bot's answer."""

    role: ChatRole
    text: str
    created_at: datetime
    message_id: int | None = None


def add_chat_turn(
    conn: sqlite3.Connection,
    *,
    chat_id: int,
    story_id: int,
    role: ChatRole,
    text: str,
    created_at: datetime,
    message_id: int | None = None,
) -> int:
    """Append one turn to the conversation about ``story_id`` in ``chat_id``; return its id. Doesn't commit.

    The bot records the question and the answer together, only after the
    answer was sent, so a failed answer leaves no dangling question that
    would show up as history next time.
    """
    if role not in ("user", "assistant"):
        raise ValueError(f"unknown chat role {role!r}: use 'user' or 'assistant'")
    cursor = conn.execute(
        """
        INSERT INTO chat_turns (chat_id, story_id, role, text, message_id, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (chat_id, story_id, role, text, message_id, to_utc_iso(created_at)),
    )
    return cursor.lastrowid


def get_chat_turns(conn: sqlite3.Connection, chat_id: int, story_id: int, limit: int) -> list[ChatTurn]:
    """The latest ``limit`` turns about ``story_id`` in ``chat_id``, oldest first.

    Selected newest-first (so ``LIMIT`` keeps the most recent ones), then
    reversed into reading order for the prompt. Ordered by ``id`` rather than
    ``created_at``: a question and its answer are saved in the same second.
    """
    if limit <= 0:
        return []
    rows = conn.execute(
        """
        SELECT role, text, created_at, message_id FROM chat_turns
        WHERE chat_id = ? AND story_id = ?
        ORDER BY id DESC LIMIT ?
        """,
        (chat_id, story_id, limit),
    ).fetchall()
    return [
        ChatTurn(
            role=row["role"],
            text=row["text"],
            created_at=datetime.fromisoformat(row["created_at"]),
            message_id=row["message_id"],
        )
        for row in reversed(rows)
    ]


def get_latest_discussed_story(conn: sqlite3.Connection, chat_id: int, *, since: datetime) -> SentStory | None:
    """The story of this chat's most recent chat turn, if that turn is at or after ``since``; else None.

    Lets a plain (non-reply) message continue the conversation: users often
    type a follow-up without using Telegram's Reply. Only the latest turn
    counts (by id), so the conversation the user just had wins, and an old
    one never resumes by surprise once the window has passed.
    ``message_id`` of the result is that turn's message (may be None).
    """
    row = conn.execute(
        "SELECT story_id, message_id, created_at FROM chat_turns WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
        (chat_id,),
    ).fetchone()
    if row is None or row["created_at"] < to_utc_iso(since):
        return None
    return _sent_story(conn, row["story_id"], chat_id=chat_id, message_id=row["message_id"])


# --- users (Milestone 6) ---------------------------------------------------


@dataclass(frozen=True)
class User:
    """A registered chat (the bot only serves private chats, so chat id = user id).

    ``topics`` is None until the user picks topics (they get the defaults
    then); an empty tuple can't be stored through the bot (the picker keeps
    at least one), and is treated like None by the bot.
    """

    chat_id: int
    created_at: datetime
    last_seen_at: datetime
    topics: tuple[str, ...] | None
    active: bool
    is_admin: bool
    digest_time: str | None = None
    timezone: str | None = None
    paused: bool = False
    last_digest_on: date | None = None
    stories: int | None = None  # stories per topic (/stories); None = config.STORIES_PER_TOPIC


def _parse_date(value: str | None) -> date | None:
    """``"2026-12-15"`` -> a date; NULL or unreadable -> None (treated as "never delivered")."""
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _parse_topics(value: str | None) -> tuple[str, ...] | None:
    """``users.topics`` -> a tuple of keys; NULL or unreadable JSON -> None (the defaults).

    Unreadable JSON can only come from a hand edit; falling back to the
    defaults beats crashing the digest job for every user.
    """
    if value is None:
        return None
    try:
        keys = json.loads(value)
    except ValueError:
        return None
    if not isinstance(keys, list):
        return None
    return tuple(k for k in keys if isinstance(k, str))


def _user(row: sqlite3.Row) -> User:
    return User(
        chat_id=row["chat_id"],
        created_at=datetime.fromisoformat(row["created_at"]),
        last_seen_at=datetime.fromisoformat(row["last_seen_at"]),
        topics=_parse_topics(row["topics"]),
        active=bool(row["active"]),
        is_admin=bool(row["is_admin"]),
        digest_time=row["digest_time"],
        timezone=row["timezone"],
        paused=bool(row["paused"]),
        last_digest_on=_parse_date(row["last_digest_on"]),
        stories=row["stories"],
    )


def get_user(conn: sqlite3.Connection, chat_id: int) -> User | None:
    """The user of ``chat_id``, or None if this chat never registered."""
    row = conn.execute("SELECT * FROM users WHERE chat_id = ?", (chat_id,)).fetchone()
    return _user(row) if row is not None else None


def list_users(conn: sqlite3.Connection, *, active_only: bool = False) -> list[User]:
    """Every user (``active_only``: only those we can still message), oldest registration first.

    A few hundred rows at most. Which topics a user gets (their choice, else
    the defaults) is decided by the bot (``BotState.user_topics``), in one
    place, not in SQL.
    """
    query = "SELECT * FROM users" + (" WHERE active = 1" if active_only else "") + " ORDER BY created_at, chat_id"
    return [_user(row) for row in conn.execute(query)]


def upsert_user_seen(conn: sqlite3.Connection, chat_id: int, now: datetime, *, is_admin: bool = False) -> bool:
    """Record that ``chat_id`` just used the bot; return True if the user was created. Doesn't commit.

    Creates the user if missing, else refreshes ``last_seen_at``. Also sets
    ``active = 1`` (a user who wrote to us can be written to again: they
    unblocked the bot) and ``is_admin`` (the config's admin list is the truth,
    so a removed admin loses the flag on their next visit). Two statements
    (``INSERT OR IGNORE`` then ``UPDATE``) instead of one ``ON CONFLICT``
    upsert, because the insert's rowcount tells whether the user is new.
    """
    seen = to_utc_iso(now)
    created = conn.execute(
        "INSERT OR IGNORE INTO users (chat_id, created_at, last_seen_at, is_admin) VALUES (?, ?, ?, ?)",
        (chat_id, seen, seen, int(is_admin)),
    ).rowcount == 1
    if not created:
        conn.execute(
            "UPDATE users SET last_seen_at = ?, active = 1, is_admin = ? WHERE chat_id = ?",
            (seen, int(is_admin), chat_id),
        )
    return created


def count_users(conn: sqlite3.Connection, *, active_only: bool = False) -> int:
    """Number of registered users (``active_only``: only those we can still message)."""
    query = "SELECT COUNT(*) FROM users" + (" WHERE active = 1" if active_only else "")
    return conn.execute(query).fetchone()[0]


def set_user_topics(conn: sqlite3.Connection, chat_id: int, topics: Sequence[str] | None) -> bool:
    """Store the user's topic keys (None = back to the defaults); False if the user doesn't exist. Doesn't commit.

    Keys are stored as given (the bot validates them against the catalog),
    deduplicated in order.
    """
    value = None if topics is None else json.dumps(list(dict.fromkeys(topics)))
    return conn.execute("UPDATE users SET topics = ? WHERE chat_id = ?", (value, chat_id)).rowcount == 1


def set_user_active(conn: sqlite3.Connection, chat_id: int, active: bool) -> bool:
    """Mark the user reachable or not (blocked the bot); False if the user doesn't exist. Doesn't commit."""
    return conn.execute("UPDATE users SET active = ? WHERE chat_id = ?", (int(active), chat_id)).rowcount == 1


def sync_admins(conn: sqlite3.Connection, admin_ids: Iterable[int], now: datetime) -> None:
    """Make exactly ``admin_ids`` the admins: create missing ones, set and clear the flags. Doesn't commit.

    Run at startup, so the owner is a user (and gets the daily digest) before
    ever writing to the bot again, and a chat removed from the admin list
    loses the flag. A created admin's ``last_seen_at`` is ``now``.
    """
    ids = sorted(set(admin_ids))
    stamp = to_utc_iso(now)
    conn.executemany(
        "INSERT OR IGNORE INTO users (chat_id, created_at, last_seen_at) VALUES (?, ?, ?)",
        ((chat_id, stamp, stamp) for chat_id in ids),
    )
    conn.execute("UPDATE users SET is_admin = 0 WHERE is_admin = 1")
    conn.executemany("UPDATE users SET is_admin = 1 WHERE chat_id = ?", ((chat_id,) for chat_id in ids))


def register_known_chats(conn: sqlite3.Connection) -> int:
    """Create a user for every private chat seen in ``story_messages`` / ``chat_turns``; return how many. Doesn't commit.

    Keeps the chats of the M4 allowlist era (their digests and conversations)
    when the users table appears. Meant to run **once**, on the empty table
    (``pipeline.init_users`` checks): run later, it would bring back users
    deleted since. A user-delete command must also delete the chat's
    ``story_messages`` and ``chat_turns`` (personal data). Dates come from that history: first message
    as ``created_at``, latest as ``last_seen_at``. Private chats have positive
    ids (groups are negative), and existing users are left untouched.
    """
    return conn.execute(
        """
        INSERT OR IGNORE INTO users (chat_id, created_at, last_seen_at)
        SELECT chat_id, MIN(at), MAX(at) FROM (
            SELECT chat_id, sent_at AS at FROM story_messages
            UNION ALL
            SELECT chat_id, created_at AS at FROM chat_turns
        )
        WHERE chat_id > 0
        GROUP BY chat_id
        """
    ).rowcount


def _update_user(conn: sqlite3.Connection, chat_id: int, column: str, value: object) -> bool:
    """``UPDATE users SET <column> = ?`` for one user; False if the user doesn't exist. Doesn't commit.

    ``column`` is an identifier from this module (never user input); the value is a ``?`` parameter.
    """
    return conn.execute(f"UPDATE users SET {column} = ? WHERE chat_id = ?", (value, chat_id)).rowcount == 1


def set_user_digest_time(conn: sqlite3.Connection, chat_id: int, digest_time: str | None) -> bool:
    """Store the user's delivery time (``"HH:MM"``, validated by the bot; None = the default). Doesn't commit."""
    return _update_user(conn, chat_id, "digest_time", digest_time)


def set_user_timezone(conn: sqlite3.Connection, chat_id: int, tz_name: str | None) -> bool:
    """Store the user's IANA timezone name (validated by the bot; None = the default). Doesn't commit."""
    return _update_user(conn, chat_id, "timezone", tz_name)


def set_user_paused(conn: sqlite3.Connection, chat_id: int, paused: bool) -> bool:
    """Pause or resume the user's daily digest; False if the user doesn't exist. Doesn't commit."""
    return _update_user(conn, chat_id, "paused", int(paused))


def set_user_stories(conn: sqlite3.Connection, chat_id: int, n: int | None) -> bool:
    """Store how many stories per topic the user gets (validated by the bot; None = the default). Doesn't commit."""
    return _update_user(conn, chat_id, "stories", n)


def set_last_digest_on(conn: sqlite3.Connection, deliveries: Iterable[tuple[int, date]]) -> None:
    """Record ``(chat_id, local_day)`` scheduled deliveries; never moves a date backwards. Doesn't commit.

    ``MAX`` on ISO date strings (they sort as dates) keeps a later day when
    an older one arrives (e.g. a timezone change carried the date forward).
    """
    conn.executemany(
        """
        UPDATE users SET last_digest_on = CASE
            WHEN last_digest_on IS NULL OR last_digest_on < ? THEN ? ELSE last_digest_on END
        WHERE chat_id = ?
        """,
        ((day.isoformat(), day.isoformat(), chat_id) for chat_id, day in deliveries),
    )


def mark_received_today(conn: sqlite3.Connection, day: date, tz: tzinfo) -> int:
    """Set ``last_digest_on = day`` for users who received a message of ``day``'s digest on ``day``. Doesn't commit.

    For the switch from the single daily job to per-user times: a user the
    old job already served today mustn't get the digest again. Only users
    with no delivery recorded yet and no timezone of their own (``day`` and
    ``tz`` are the server's, ``DIGEST_TIMEZONE``, which is theirs then).
    Story messages of chat answers count only if the story is from a digest
    created that day too, i.e. today's digest reached them. Returns the
    number of users marked.
    """
    start, end = (to_utc_iso(bound) for bound in local_day_bounds(day, tz))
    return conn.execute(
        """
        UPDATE users SET last_digest_on = ?
        WHERE last_digest_on IS NULL AND timezone IS NULL AND chat_id IN (
            SELECT sm.chat_id FROM story_messages AS sm
            JOIN digest_stories AS ds ON ds.id = sm.story_id
            JOIN digests AS d ON d.id = ds.digest_id
            WHERE sm.sent_at >= ? AND sm.sent_at < ? AND d.created_at >= ? AND d.created_at < ?
        )
        """,
        (day.isoformat(), start, end, start, end),
    ).rowcount


def chats_with_stories(conn: sqlite3.Connection, story_ids: Iterable[int]) -> set[int]:
    """The chats that have a ``story_messages`` row for any of ``story_ids`` (i.e. already got that digest).

    The tick asks this once per topic before sending, so a run interrupted
    by a crash resumes without duplicates: a chat already sent a topic's
    digest (by the tick or by ``/digest``) skips it. One ``IN (?, ...)``
    query; the placeholders are generated, the ids are parameters.
    """
    ids = sorted(set(story_ids))
    if not ids:
        return set()
    placeholders = ", ".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT DISTINCT chat_id FROM story_messages WHERE story_id IN ({placeholders})", ids
    )
    return {row["chat_id"] for row in rows}


@dataclass(frozen=True)
class DeletedData:
    """Rows removed by ``delete_user_data``, per table (``usage``: daily counter rows)."""

    users: int
    story_messages: int
    chat_turns: int
    usage: int = 0


def delete_user_data(conn: sqlite3.Connection, chat_id: int, *, keep_usage_from: date | None = None) -> DeletedData:
    """Delete every row about ``chat_id``: the user (settings, delivery record), story messages, chat turns, usage. Doesn't commit.

    Call it in one ``with conn:`` so the data goes all at once. Digests and
    articles aren't personal (shared by every user) and stay.

    ``keep_usage_from``: usage rows of this day and later are kept (the bot
    passes today's server day), so ``/forget`` then ``/start`` can't reset
    the daily caps. They're deleted by the daily prune once the day is over
    (``prune_usage``). None deletes every usage row.
    """
    params = (chat_id,)
    if keep_usage_from is None:
        usage = conn.execute("DELETE FROM usage WHERE chat_id = ?", params).rowcount
    else:
        usage = conn.execute(
            "DELETE FROM usage WHERE chat_id = ? AND day < ?", (chat_id, keep_usage_from.isoformat())
        ).rowcount
    return DeletedData(
        users=conn.execute("DELETE FROM users WHERE chat_id = ?", params).rowcount,
        story_messages=conn.execute("DELETE FROM story_messages WHERE chat_id = ?", params).rowcount,
        chat_turns=conn.execute("DELETE FROM chat_turns WHERE chat_id = ?", params).rowcount,
        usage=usage,
    )


def prune_chat_history(conn: sqlite3.Connection, before: datetime) -> tuple[int, int]:
    """Delete chat turns and story messages older than ``before``; return ``(turns, story_messages)``. Doesn't commit.

    Retention for personal data (``CHAT_TURN_RETENTION_DAYS``). A reply to a
    pruned story message then gets the bot's "not a story" answer
    (``get_story_for_message`` returns None), and an old conversation is
    long past the follow-up window, so nothing breaks. Timestamps are UTC
    ISO-8601 strings, so the comparison is textual.
    """
    cutoff = to_utc_iso(before)
    turns = conn.execute("DELETE FROM chat_turns WHERE created_at < ?", (cutoff,)).rowcount
    messages = conn.execute("DELETE FROM story_messages WHERE sent_at < ?", (cutoff,)).rowcount
    return turns, messages


# --- fair-use counters and admin stats (Milestone 6) ------------------------


@dataclass(frozen=True)
class Usage:
    """One chat's counters for one day (all zero when it has no row yet)."""

    questions: int = 0
    web_searches: int = 0
    llm_calls: int = 0


@dataclass(frozen=True)
class UsageTotals:
    """Every chat's counters for one day added up; ``users`` = chats that asked at least one question."""

    users: int = 0
    questions: int = 0
    web_searches: int = 0
    llm_calls: int = 0


def add_usage(
    conn: sqlite3.Connection, chat_id: int, day: date, *, questions: int = 0, web_searches: int = 0, llm_calls: int = 0
) -> None:
    """Add to ``chat_id``'s counters for ``day`` (the row is created on first use). Doesn't commit.

    One ``INSERT ... ON CONFLICT DO UPDATE`` (SQLite >= 3.24): the increment
    happens inside the statement, so two writers can't lose an update the
    way a read-then-write would.
    """
    conn.execute(
        """
        INSERT INTO usage (chat_id, day, questions, web_searches, llm_calls) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (chat_id, day) DO UPDATE SET
            questions = questions + excluded.questions,
            web_searches = web_searches + excluded.web_searches,
            llm_calls = llm_calls + excluded.llm_calls
        """,
        (chat_id, day.isoformat(), questions, web_searches, llm_calls),
    )


def get_usage(conn: sqlite3.Connection, chat_id: int, day: date) -> Usage:
    """``chat_id``'s counters for ``day`` (zeros if it has none)."""
    row = conn.execute(
        "SELECT questions, web_searches, llm_calls FROM usage WHERE chat_id = ? AND day = ?",
        (chat_id, day.isoformat()),
    ).fetchone()
    if row is None:
        return Usage()
    return Usage(questions=row["questions"], web_searches=row["web_searches"], llm_calls=row["llm_calls"])


def usage_totals(conn: sqlite3.Connection, day: date) -> UsageTotals:
    """Every chat's counters for ``day`` added up (the global cap and ``/stats``)."""
    row = conn.execute(
        """
        SELECT COUNT(CASE WHEN questions > 0 THEN 1 END) AS users,
               COALESCE(SUM(questions), 0) AS questions,
               COALESCE(SUM(web_searches), 0) AS web_searches,
               COALESCE(SUM(llm_calls), 0) AS llm_calls
        FROM usage WHERE day = ?
        """,
        (day.isoformat(),),
    ).fetchone()
    return UsageTotals(
        users=row["users"], questions=row["questions"], web_searches=row["web_searches"], llm_calls=row["llm_calls"]
    )


def prune_usage(conn: sqlite3.Connection, before: date, today: date | None = None) -> int:
    """Delete usage rows of days before ``before`` (retention); return how many. Doesn't commit.

    With ``today``: also the rows of past days of chats that no longer have a
    user row (they ``/forget``-ed: their current day's row was kept only so
    the daily cap still applied, see ``delete_user_data``).
    ISO dates sort as text, so the comparisons are string comparisons.
    """
    deleted = conn.execute("DELETE FROM usage WHERE day < ?", (before.isoformat(),)).rowcount
    if today is not None:
        deleted += conn.execute(
            "DELETE FROM usage WHERE day < ? AND chat_id NOT IN (SELECT chat_id FROM users)",
            (today.isoformat(),),
        ).rowcount
    return deleted


QuestionStatus = Literal["ok", "user-cap", "global-cap"]


def reserve_question(
    conn: sqlite3.Connection, chat_id: int, day: date, *, per_user: int | None, total: int | None
) -> tuple[QuestionStatus, Usage]:
    """Count one question (and its first LLM call) for ``chat_id`` if under both caps; return ``(status, usage)``. **Commits.**

    Check and increment happen in one ``BEGIN IMMEDIATE`` transaction: it
    takes SQLite's write lock before the reads, so two threads (or
    processes) can't both read "14" and both count a 15th question. Nothing
    is written when a cap is reached. ``per_user`` / ``total`` None = no
    such cap (admins). ``usage`` is the chat's counters after the call.
    Must be called outside any open transaction on ``conn``.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        mine = get_usage(conn, chat_id, day)
        status: QuestionStatus = "ok"
        if per_user is not None and mine.questions >= per_user:
            status = "user-cap"
        elif total is not None and usage_totals(conn, day).questions >= total:
            status = "global-cap"
        else:
            add_usage(conn, chat_id, day, questions=1, llm_calls=1)
            mine = get_usage(conn, chat_id, day)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return status, mine


@dataclass(frozen=True)
class UserStats:
    """User counts for ``/stats``: ``new_today`` / ``seen_today`` are within the given day's bounds."""

    total: int
    active: int
    paused: int
    new_today: int
    seen_today: int


def user_stats(conn: sqlite3.Connection, start: datetime, end: datetime) -> UserStats:
    """Counts of users: all, active, paused (active or not), created and seen within ``[start, end)``.

    One query; ``last_seen_at`` is refreshed at most every
    ``USER_SEEN_UPDATE_MINUTES``, which is precise enough for "seen today".
    """
    lo, hi = to_utc_iso(start), to_utc_iso(end)
    row = conn.execute(
        """
        SELECT COUNT(*) AS total,
               COALESCE(SUM(active), 0) AS active,
               COALESCE(SUM(paused), 0) AS paused,
               COUNT(CASE WHEN created_at >= ? AND created_at < ? THEN 1 END) AS new_today,
               COUNT(CASE WHEN last_seen_at >= ? AND last_seen_at < ? THEN 1 END) AS seen_today
        FROM users
        """,
        (lo, hi, lo, hi),
    ).fetchone()
    return UserStats(
        total=row["total"], active=row["active"], paused=row["paused"],
        new_today=row["new_today"], seen_today=row["seen_today"],
    )


def stories_choices(conn: sqlite3.Connection, default: int = config.STORIES_PER_TOPIC) -> dict[int, int]:
    """Users per stories-per-topic setting (NULL counted as ``default``), e.g. ``{3: 2, 5: 7}``; for ``/stats``."""
    rows = conn.execute(
        "SELECT COALESCE(stories, ?) AS n, COUNT(*) AS users FROM users GROUP BY n ORDER BY n", (default,)
    )
    return {row["n"]: row["users"] for row in rows}


@dataclass(frozen=True)
class DigestDelivery:
    """A digest built in a given period and how many distinct chats have one of its story messages."""

    digest_id: int
    topic: str
    model: str
    created_at: datetime
    recipients: int


def digest_deliveries(conn: sqlite3.Connection, start: datetime, end: datetime) -> list[DigestDelivery]:
    """The digests created within ``[start, end)``, oldest first, each with its number of recipient chats.

    A recipient is a chat with a ``story_messages`` row for one of the
    digest's stories (chat answers are recorded there too, but a chat can
    only discuss a story it was sent). A digest with no stories has no
    story messages, so it shows 0 recipients.
    """
    rows = conn.execute(
        """
        SELECT d.id, d.topic, d.model, d.created_at,
               (SELECT COUNT(DISTINCT sm.chat_id)
                FROM story_messages AS sm JOIN digest_stories AS ds ON ds.id = sm.story_id
                WHERE ds.digest_id = d.id) AS recipients
        FROM digests AS d
        WHERE d.created_at >= ? AND d.created_at < ?
        ORDER BY d.created_at, d.id
        """,
        (to_utc_iso(start), to_utc_iso(end)),
    ).fetchall()
    return [
        DigestDelivery(
            digest_id=row["id"], topic=row["topic"], model=row["model"],
            created_at=datetime.fromisoformat(row["created_at"]), recipients=row["recipients"],
        )
        for row in rows
    ]


@dataclass(frozen=True)
class ArticleStats:
    """Article counts for ``/stats``: total, fetched since a time, per topic, and the latest ``fetched_at``."""

    total: int
    fetched_since: int
    per_topic: dict[str, int]
    last_fetched_at: datetime | None


def article_stats(conn: sqlite3.Connection, since: datetime) -> ArticleStats:
    """How many articles are stored (per topic), how many were fetched since ``since``, and the latest fetch.

    ``MAX(fetched_at)`` stands in for "last ingest": an ingest run that found
    nothing new leaves no trace in SQLite (the bot logs it).
    """
    per_topic = count_articles(conn)
    row = conn.execute(
        "SELECT MAX(fetched_at) AS last, COUNT(CASE WHEN fetched_at >= ? THEN 1 END) AS recent FROM articles",
        (to_utc_iso(since),),
    ).fetchone()
    last = datetime.fromisoformat(row["last"]) if row["last"] else None
    return ArticleStats(
        total=sum(per_topic.values()), fetched_since=row["recent"], per_topic=per_topic, last_fetched_at=last,
    )
