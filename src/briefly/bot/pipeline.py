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
from briefly.bot import delivery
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


def find_digest_for_day(db_path: Path, topic: str, day: date, tz: tzinfo) -> db.StoredDigest | None:
    """The digest of ``topic`` built on the local ``day`` in ``tz``, or None (the scheduled job's "previous day")."""
    with open_db(db_path) as conn:
        return db.get_digest_for_day(conn, topic, day, tz)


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
class DigestHeader:
    """What a digest's header message is made of, so it can be re-rendered for fewer stories."""

    topic_label: str
    day: date


@dataclass(frozen=True)
class OutgoingMessage:
    """One message to send: HTML text, and the story it shows (None for a header).

    ``header`` is set on a digest's header message only (see ``limit_stories``).
    """

    text: str
    story_id: int | None = None
    header: DigestHeader | None = None


def digest_messages(
    digest: db.StoredDigest | None, articles: Sequence, topic_label: str, day: date
) -> list[OutgoingMessage]:
    """A header, then one message per story (pure: ``articles`` are the stories' article rows)."""
    stories = digest.stories if digest is not None else ()
    header = DigestHeader(topic_label, day)
    messages = [OutgoingMessage(format_digest_header(topic_label, day, len(stories)), header=header)]
    for story in stories:
        text = format_story(story, articles, rank=story.rank, topic_label=topic_label)
        messages.append(OutgoingMessage(text, story.id))
    return messages


def limit_stories(messages: Sequence[OutgoingMessage], n: int) -> list[OutgoingMessage]:
    """A topic's messages with only the first ``n`` story messages (pure); other messages are kept.

    The digest is built once per topic and day with ``STORIES_PER_TOPIC``
    stories, already ranked best first, and each user's ``/stories`` choice
    only trims it at send time: no extra LLM call, and every user of a topic
    shares the same story ids (so ``chats_already_sent`` and replies work
    unchanged). When stories are dropped, a header message (``header`` set)
    is re-rendered with the count actually sent, so it never says "Top 5"
    above 3 stories; a header without ``header`` (tests, other callers) is
    kept as it is. ``n`` at or above the number of stories returns the
    messages unchanged.
    """
    total = sum(m.story_id is not None for m in messages)
    if n >= total:
        return list(messages)
    kept = max(n, 0)
    out: list[OutgoingMessage] = []
    seen = 0
    for m in messages:
        if m.story_id is not None:
            seen += 1
            if seen > kept:
                continue
        elif m.header is not None:
            m = OutgoingMessage(format_digest_header(m.header.topic_label, m.header.day, kept), header=m.header)
        out.append(m)
    return out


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
    allow_web: bool = True,
) -> ChatReply:
    """``chat.answer_question`` on a connection of this thread (reads only; nothing is saved).

    ``web_search`` / ``web_cap`` are passed through (None = no web search / no
    cap), and ``allow_web`` (False: this chat's daily web searches are used up).

    Raises:
        LLMError: the call failed (the handler tells the user to try again).
    """
    with open_db(db_path) as conn:
        return answer_question(
            conn, qdrant, llm, chat_id=sent.chat_id, story=sent, question=question, now=now,
            web_search=web_search, web_cap=web_cap, allow_web=allow_web,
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
    db_path: Path, chat_id: int, now: datetime, *, is_admin: bool = False, max_users: int | None = None,
    delivered_on: date | None = None,
) -> TouchResult:
    """Register ``chat_id`` or refresh its ``last_seen_at``, in one short transaction. **Commits.**

    ``max_users``: a *new* chat is refused (``full``, nothing written) once
    that many **active** users exist; None = no cap (admins, allowlist mode).
    Users who blocked the bot (inactive) don't count, so their slots free up.
    An existing user always passes, even over the cap (e.g. the cap was
    lowered, or an inactive user comes back while the bot is full: the slot
    was theirs), and is reactivated (see ``db.upsert_user_seen``).
    ``users`` in the result is the number of active users.

    ``delivered_on``: stored as a *new* user's ``last_digest_on`` (the gate
    passes today's date when the default delivery time has already passed,
    see ``delivery.skip_today_for_new_user``); ignored for existing users.

    The count-then-insert isn't atomic against another *process*, but the bot
    is the only writer of ``users`` and its access gate handles one update at
    a time, so the cap can't be overshot by a race.
    """
    with open_db(db_path) as conn:
        with conn:
            if max_users is not None and db.get_user(conn, chat_id) is None:
                users = db.count_users(conn, active_only=True)
                if users >= max_users:
                    return TouchResult("full", users)
            created = db.upsert_user_seen(conn, chat_id, now, is_admin=is_admin)
            if created and delivered_on is not None:
                db.set_last_digest_on(conn, [(chat_id, delivered_on)])
            users = db.count_users(conn, active_only=True)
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


def init_users(
    db_path: Path, admin_ids: Sequence[int], now: datetime, tz: tzinfo | None = None
) -> dict[int, datetime]:
    """Startup: sync the admins, register the chats of older history, return the active users' last_seen.

    ``tz`` (the server's ``DIGEST_TIMEZONE``): users who already received
    today's digest but have no delivery recorded are marked delivered
    (``db.mark_received_today``). That covers the switch from the single
    08:00 job to per-user times (the old job didn't record deliveries), so
    nobody gets the digest twice on the day of the deploy. None = skip it:
    the bot passes ``tz`` only on the start where the migration has just
    added ``users.last_digest_on`` (a one-time fix, not run on every start).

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
            received = db.mark_received_today(conn, now.astimezone(tz).date(), tz) if tz is not None else 0
        users = db.list_users(conn)
    if backfilled:
        logger.info("registered %d chats from the message history as users", backfilled)
    if received:
        logger.info("%d users already received today's digest: marked delivered", received)
    return {u.chat_id: u.last_seen_at for u in users if u.active}


def init_database(db_path: Path) -> dict[str, list[str]]:
    """Create any missing tables and columns; return the columns added per table (``db.init_db``). Safe on every start."""
    with open_db(db_path) as conn:
        return db.init_db(conn)


# --- delivery settings, deliveries, privacy (M6) ----------------------------


def _update_or_create(conn, chat_id: int, now: datetime, update: Callable[[], bool]) -> None:
    """Run ``update``; if the user is missing (deleted meanwhile), create them and run it again. Doesn't commit."""
    if not update():
        db.upsert_user_seen(conn, chat_id, now)
        update()


def save_digest_time(db_path: Path, chat_id: int, digest_time: str, now: datetime) -> db.User:
    """Store the user's delivery time (``"HH:MM"``, already validated); return the updated user. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            _update_or_create(conn, chat_id, now, lambda: db.set_user_digest_time(conn, chat_id, digest_time))
        return db.get_user(conn, chat_id)


def save_timezone(db_path: Path, chat_id: int, tz_name: str, now: datetime, default_tz: tzinfo) -> db.User:
    """Store the user's timezone (a canonical IANA name); return the updated user. **Commits.**

    If the user got today's digest, the new local day may count as
    delivered too (``delivery.carried_over_day``), so a move east doesn't
    resend the same digest.
    """
    with open_db(db_path) as conn:
        with conn:
            user = db.get_user(conn, chat_id)
            if user is None:  # deleted meanwhile (normally the gate just registered them)
                db.upsert_user_seen(conn, chat_id, now)
                user = db.get_user(conn, chat_id)
            old_tz = delivery.user_zone(user, default_tz)
            db.set_user_timezone(conn, chat_id, tz_name)
            user = db.get_user(conn, chat_id)
            carried = delivery.carried_over_day(user, now, old_tz, delivery.user_zone(user, default_tz))
            if carried is not None:
                db.set_last_digest_on(conn, [(chat_id, carried)])
        return db.get_user(conn, chat_id)


def save_stories(db_path: Path, chat_id: int, n: int, now: datetime) -> db.User:
    """Store how many stories per topic the user gets (already validated); return the updated user. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            _update_or_create(conn, chat_id, now, lambda: db.set_user_stories(conn, chat_id, n))
        return db.get_user(conn, chat_id)


def save_paused(db_path: Path, chat_id: int, paused: bool, now: datetime) -> db.User:
    """Pause or resume the user's daily digest; return the updated user. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            _update_or_create(conn, chat_id, now, lambda: db.set_user_paused(conn, chat_id, paused))
        return db.get_user(conn, chat_id)


def chats_already_sent(db_path: Path, messages: Sequence[OutgoingMessage]) -> set[int]:
    """The chats that already have one of these messages' stories (see ``db.chats_with_stories``).

    A digest with no stories (only a header) can't be detected: it's sent again, which is harmless.
    """
    story_ids = [m.story_id for m in messages if m.story_id is not None]
    if not story_ids:
        return set()
    with open_db(db_path) as conn:
        return db.chats_with_stories(conn, story_ids)


def mark_delivered(db_path: Path, deliveries: Sequence[tuple[int, date]]) -> None:
    """Record ``(chat_id, local_day)`` scheduled deliveries in one transaction. **Commits.**"""
    if not deliveries:
        return
    with open_db(db_path) as conn:
        with conn:
            db.set_last_digest_on(conn, deliveries)


def forget_user(db_path: Path, chat_id: int, today: date | None = None) -> db.DeletedData:
    """Delete everything stored about ``chat_id`` (user row, story messages, chat turns, usage) at once. **Commits.**

    ``today`` (the server day): that day's usage row is kept, so the daily
    caps still apply after ``/forget`` (see ``db.delete_user_data``).
    """
    with open_db(db_path) as conn:
        with conn:
            return db.delete_user_data(conn, chat_id, keep_usage_from=today)


def prune_chat_history(db_path: Path, now: datetime, days: int) -> tuple[int, int]:
    """Delete chat turns and story messages older than ``days``; return ``(turns, story_messages)``. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            return db.prune_chat_history(conn, now - timedelta(days=days))


# --- fair use and admin stats (M6) ------------------------------------------


def read_usage(db_path: Path, chat_id: int, day: date) -> tuple[db.Usage, db.UsageTotals]:
    """``chat_id``'s counters and everyone's totals for ``day``, on one connection (the caps check)."""
    with open_db(db_path) as conn:
        return db.get_usage(conn, chat_id, day), db.usage_totals(conn, day)


def add_usage(
    db_path: Path, chat_id: int, day: date, *, questions: int = 0, web_searches: int = 0, llm_calls: int = 0
) -> db.Usage:
    """Add to ``chat_id``'s counters for ``day``; return them after the update. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            db.add_usage(conn, chat_id, day, questions=questions, web_searches=web_searches, llm_calls=llm_calls)
        return db.get_usage(conn, chat_id, day)


def prune_usage(db_path: Path, today: date, days: int) -> int:
    """Delete usage rows older than ``days`` days, and past days' rows of deleted chats; return how many. **Commits.**"""
    with open_db(db_path) as conn:
        with conn:
            return db.prune_usage(conn, today - timedelta(days=days), today)


def reserve_question(
    db_path: Path, chat_id: int, day: date, *, per_user: int | None, total: int | None
) -> tuple[str, db.Usage]:
    """``db.reserve_question`` on a connection of this thread: count the question only if under the caps. **Commits.**"""
    with open_db(db_path) as conn:
        return db.reserve_question(conn, chat_id, day, per_user=per_user, total=total)


@dataclass(frozen=True)
class Stats:
    """What ``/stats`` shows from SQLite for the server ``day`` (the in-memory parts come from ``BotState``)."""

    day: date
    users: db.UserStats
    usage: db.UsageTotals
    digests: tuple[db.DigestDelivery, ...]
    articles: db.ArticleStats
    # (stories per topic, users) pairs, smallest first (db.stories_choices)
    stories: tuple[tuple[int, int], ...] = ()


def collect_stats(db_path: Path, day: date, tz: tzinfo) -> Stats:
    """The ``/stats`` numbers for the local ``day`` in ``tz``: a handful of aggregate queries on one connection.

    Cheap on purpose (an admin may send it often): every query is a single
    ``COUNT``/``SUM`` over small tables, or the day's few digests.
    """
    start, end = db.local_day_bounds(day, tz)
    with open_db(db_path) as conn:
        return Stats(
            day=day,
            users=db.user_stats(conn, start, end),
            usage=db.usage_totals(conn, day),
            digests=tuple(db.digest_deliveries(conn, start, end)),
            articles=db.article_stats(conn, start),
            stories=tuple(db.stories_choices(conn).items()),
        )
