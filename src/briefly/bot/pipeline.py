"""The bot's blocking work, run in worker threads with ``asyncio.to_thread``.

Every function here is synchronous and **opens its own short-lived SQLite
connection** (``open_db``) in the thread it runs in, because a sqlite3
connection must stay in the thread that created it. Nothing here holds a
connection between calls, so the event loop and the worker threads never
share one; WAL mode (``db.connect``) lets a reader run while a writer works.

Qdrant is different: local mode allows only one client per storage folder,
so the bot creates one and every thread shares it through ``LockedQdrant``,
which serializes calls with a ``threading.Lock`` (see its docstring for why
the lock is needed).
"""
import functools
import logging
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient

from briefly import config, db
from briefly.bot.format import format_digest_header, format_story
from briefly.chat import ChatReply, answer_question
from briefly.digest.digest import build_topic_digest, save_digest
from briefly.index.store import index_pending
from briefly.ingest.fetch import ingest_all
from briefly.llm.client import LLMClient
from briefly.sources import Topic
from briefly.web.search import DailyCap, WebSearch

logger = logging.getLogger(__name__)


@contextmanager
def open_db(path: Path) -> Iterator[sqlite3.Connection]:
    """A connection for one unit of work, closed on exit (``with conn:`` still commits).

    Opening a SQLite connection costs well under a millisecond, so one per
    job or per handler call is cheap and keeps every connection in one thread.
    """
    conn = db.connect(path)
    try:
        yield conn
    finally:
        conn.close()


class LockedQdrant:
    """A ``QdrantClient`` stand-in whose method calls hold a shared ``threading.Lock``.

    Why a lock: local (embedded) Qdrant is plain Python: each collection keeps
    its points in numpy arrays and dicts, and an upsert resizes and rewrites
    them with no internal locking, so a search running in another thread at
    the same time could read a half-updated collection. Its persistence layer
    is also a single sqlite3 connection, which mustn't be used by two threads
    at once. In the bot, the ingest job (upserts) and a digest build (vector
    reads for clustering) can run in parallel worker threads.

    Why a proxy rather than ``with lock:`` around each caller: the lock is
    held only for the duration of each Qdrant call, never during embedding or
    the Gemini call (up to minutes), and new code can't forget to take it.
    Each call is atomic; nothing in the pipeline needs several calls to be
    atomic together (``index_pending`` upserts *before* marking rows in SQLite,
    so it is crash- and interleave-safe). The lock isn't re-entrant, which is
    fine: a Qdrant method never calls back into this proxy.
    """

    def __init__(self, client: QdrantClient, lock: threading.Lock) -> None:
        self._client = client
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        @functools.wraps(attr)
        def locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return locked


# --- ingest job ------------------------------------------------------------


@dataclass(frozen=True)
class IngestReport:
    """What one ingest + index run did (logged by the job)."""

    new: int
    duplicate: int
    no_text: int
    indexed: int


def ingest_and_index(
    db_path: Path,
    qdrant: QdrantClient | LockedQdrant,
    topics: Sequence[Topic] | None = None,
    *,
    ingest: Callable = ingest_all,
    index: Callable = index_pending,
) -> IngestReport:
    """Fetch new articles, then embed them into Qdrant, on one connection of this thread.

    ``ingest`` / ``index`` default to the M1/M2 entry points; tests pass fakes.
    ``ingest_all`` never raises for a bad feed or article (it logs and counts),
    so an exception here is a real problem (disk, DB) and propagates to the job.
    """
    with open_db(db_path) as conn:
        stats = ingest(conn, list(topics) if topics is not None else None)
        totals = sum(stats.values(), Counter())
        indexed = index(conn, qdrant)
    return IngestReport(
        new=totals["new"], duplicate=totals["duplicate"], no_text=totals["no_text"], indexed=indexed
    )


# --- digests ---------------------------------------------------------------


def find_today_digest(db_path: Path, topic: str, now: datetime, tz: tzinfo) -> db.StoredDigest | None:
    """Today's digest of ``topic`` (the local day of ``now`` in ``tz``), or None if not built yet."""
    with open_db(db_path) as conn:
        return db.get_digest_for_day(conn, topic, now.astimezone(tz).date(), tz)


def build_today_digest(
    db_path: Path,
    qdrant: QdrantClient | LockedQdrant,
    llm: LLMClient,
    topic: Topic,
    now: datetime,
    tz: tzinfo,
) -> db.StoredDigest | None:
    """Today's digest of ``topic``: the saved one if it exists, else built (one LLM call) and saved.

    Returns None when the topic has no stories in the window (nothing is
    saved then, and no LLM call is made). Re-checks for an existing digest
    first, so two triggers on the same day cost one LLM call, not two.

    Raises:
        LLMError: the LLM call failed (the caller tells the user and logs).
    """
    with open_db(db_path) as conn:
        day = now.astimezone(tz).date()
        existing = db.get_digest_for_day(conn, topic.key, day, tz)
        if existing is not None:
            return existing
        digest = build_topic_digest(conn, qdrant, llm, topic.key, label=topic.label, now=now)
        if digest is None:
            return None
        save_digest(conn, digest)  # commits
        return db.get_digest_for_day(conn, topic.key, day, tz)


@dataclass(frozen=True)
class OutgoingMessage:
    """One message to send: HTML text, and the story it shows (None for a header)."""

    text: str
    story_id: int | None = None


def digest_messages(
    digest: db.StoredDigest | None, articles: Sequence, topic_label: str, day: date
) -> list[OutgoingMessage]:
    """A header, then one message per story (pure: ``articles`` are the stories' article rows)."""
    stories = digest.stories if digest is not None else ()
    messages = [OutgoingMessage(format_digest_header(topic_label, day, len(stories)))]
    for story in stories:
        text = format_story(story, articles, rank=story.rank, topic_label=topic_label)
        messages.append(OutgoingMessage(text, story.id))
    return messages


def load_digest_messages(
    db_path: Path, digest: db.StoredDigest | None, topic_label: str, day: date
) -> list[OutgoingMessage]:
    """``digest_messages`` with the article rows read from SQLite (for the source links)."""
    if digest is None:
        return digest_messages(None, [], topic_label, day)
    ids = [i for story in digest.stories for i in story.article_ids]
    with open_db(db_path) as conn:
        articles = db.get_articles(conn, ids)
    return digest_messages(digest, articles, topic_label, day)


def record_story_messages(db_path: Path, records: Sequence[tuple[int, int, int]], sent_at: datetime) -> None:
    """Save ``(chat_id, message_id, story_id)`` rows in one transaction. **Commits.**"""
    if not records:
        return
    with open_db(db_path) as conn:
        with conn:  # one transaction for the batch
            for chat_id, message_id, story_id in records:
                db.save_story_message(
                    conn, chat_id=chat_id, message_id=message_id, story_id=story_id, sent_at=sent_at
                )


def lookup_followup_story(db_path: Path, chat_id: int, now: datetime) -> db.SentStory | None:
    """The story this chat discussed last, if within ``CHAT_FOLLOWUP_WINDOW_MINUTES`` (plain-text follow-ups)."""
    since = now - timedelta(minutes=config.CHAT_FOLLOWUP_WINDOW_MINUTES)
    with open_db(db_path) as conn:
        return db.get_latest_discussed_story(conn, chat_id, since=since)


def lookup_story(db_path: Path, chat_id: int, message_id: int) -> db.SentStory | None:
    """The story behind a message of this chat, or None (see ``db.get_story_for_message``)."""
    with open_db(db_path) as conn:
        return db.get_story_for_message(conn, chat_id, message_id)


# --- reply-to-story chat ---------------------------------------------------


def answer_story_question(
    db_path: Path,
    qdrant: QdrantClient | LockedQdrant,
    llm: LLMClient,
    sent: db.SentStory,
    question: str,
    now: datetime,
    *,
    web_search: WebSearch | None = None,
    web_cap: DailyCap | None = None,
) -> ChatReply:
    """``chat.answer_question`` on a connection of this thread (reads only; nothing is saved).

    ``web_search`` / ``web_cap`` are passed through (None = no web search / no cap).

    Raises:
        LLMError: the call failed (the handler tells the user to try again).
    """
    with open_db(db_path) as conn:
        return answer_question(
            conn, qdrant, llm, chat_id=sent.chat_id, story=sent, question=question, now=now,
            web_search=web_search, web_cap=web_cap,
        )


def record_chat_exchange(
    db_path: Path,
    *,
    chat_id: int,
    story_id: int,
    question: str,
    question_message_id: int | None,
    answer: str,
    answer_message_ids: Sequence[int],
    asked_at: datetime,
    answered_at: datetime,
) -> None:
    """Save a delivered question/answer pair and map the answer's messages to the story. **Commits.**

    One transaction: the two turns and the ``story_messages`` rows that let a
    reply to the answer continue the thread are saved together or not at all.
    """
    with open_db(db_path) as conn:
        with conn:
            db.add_chat_turn(
                conn, chat_id=chat_id, story_id=story_id, role="user", text=question,
                created_at=asked_at, message_id=question_message_id,
            )
            db.add_chat_turn(
                conn, chat_id=chat_id, story_id=story_id, role="assistant", text=answer,
                created_at=answered_at, message_id=answer_message_ids[0] if answer_message_ids else None,
            )
            for message_id in answer_message_ids:
                db.save_story_message(
                    conn, chat_id=chat_id, message_id=message_id, story_id=story_id, sent_at=answered_at
                )


# --- users (M6) -------------------------------------------------------------

UserStatus = Literal["seen", "created", "full"]


@dataclass(frozen=True)
class TouchResult:
    """What ``touch_user`` did: the user was ``seen`` (existed), ``created``, or refused (``full``).

    ``users`` is the number of registered users after the call (for the log line).
    """

    status: UserStatus
    users: int


def touch_user(
    db_path: Path, chat_id: int, now: datetime, *, is_admin: bool = False, max_users: int | None = None
) -> TouchResult:
    """Register ``chat_id`` or refresh its ``last_seen_at``, in one short transaction. **Commits.**

    ``max_users``: a *new* chat is refused (``full``, nothing written) once
    that many users exist; None = no cap (admins, allowlist mode). An existing
    user always passes, even over the cap (e.g. the cap was lowered), and is
    reactivated (see ``db.upsert_user_seen``).

    The count-then-insert isn't atomic against another *process*, but the bot
    is the only writer of ``users`` and its access gate handles one update at
    a time, so the cap can't be overshot by a race.
    """
    with open_db(db_path) as conn:
        with conn:
            if max_users is not None and db.get_user(conn, chat_id) is None:
                users = db.count_users(conn)
                if users >= max_users:
                    return TouchResult("full", users)
            created = db.upsert_user_seen(conn, chat_id, now, is_admin=is_admin)
            users = db.count_users(conn)
    return TouchResult("created" if created else "seen", users)


def get_user(db_path: Path, chat_id: int) -> db.User | None:
    """The user of ``chat_id`` (None if not registered); the bot resolves their topics with ``BotState.user_topics``."""
    with open_db(db_path) as conn:
        return db.get_user(conn, chat_id)


def save_user_topics(db_path: Path, chat_id: int, topics: Sequence[str], now: datetime) -> None:
    """Store a user's topic keys, creating the user if needed (normally the gate already did). **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            if not db.set_user_topics(conn, chat_id, topics):
                db.upsert_user_seen(conn, chat_id, now)
                db.set_user_topics(conn, chat_id, topics)


def deactivate_user(db_path: Path, chat_id: int) -> bool:
    """Mark a user unreachable (Telegram said Forbidden: bot blocked, chat deleted). **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            return db.set_user_active(conn, chat_id, False)


def list_active_users(db_path: Path) -> list[db.User]:
    """The users we can still message (``active = 1``), with their topics.

    The digest job picks each topic's recipients from these with
    ``BotState.user_topics``, the same rule ``/digest`` uses, rather than a
    second rule in SQL.
    """
    with open_db(db_path) as conn:
        return db.list_users(conn, active_only=True)


def init_users(db_path: Path, admin_ids: Sequence[int], now: datetime) -> dict[int, datetime]:
    """Startup: sync the admins, register the chats of older history, return the active users' last_seen.

    **Commits.** The returned map seeds the access gate's in-memory cache
    (``BotState.seen``): known, active chats pass without a database write
    until their ``last_seen_at`` is ``USER_SEEN_UPDATE_MINUTES`` old.
    Inactive users are left out, so their next message goes to the database
    and reactivates them.

    The history backfill (``db.register_known_chats``) runs only while the
    users table is still empty, i.e. once, on the first start with this
    table: afterwards the table is the truth, and a deleted user must not be
    resurrected from old messages. (The delete command still has to remove
    the chat's ``story_messages`` / ``chat_turns``: they're personal data.)
    """
    with open_db(db_path) as conn:
        with conn:
            first_start = db.count_users(conn) == 0
            db.sync_admins(conn, admin_ids, now)
            backfilled = db.register_known_chats(conn) if first_start else 0
        users = db.list_users(conn)
    if backfilled:
        logger.info("registered %d chats from the message history as users", backfilled)
    return {u.chat_id: u.last_seen_at for u in users if u.active}


def init_database(db_path: Path) -> None:
    """Create any missing tables (``story_messages``, ``chat_turns`` on an older database). Safe on every start."""
    with open_db(db_path) as conn:
        db.init_db(conn)
