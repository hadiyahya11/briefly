"""The Telegram bot: handlers, scheduled jobs and the ``Application`` that ties them together.

One process does everything: python-telegram-bot (PTB) long-polls Telegram
for updates (no public URL needed) and its ``JobQueue`` runs

* ``ingest_job`` every ``INGEST_EVERY_HOURS`` (first run shortly after start
  if ``RUN_INGEST_ON_START``): fetch feeds, then embed new articles;
* ``digest_job`` every ``DIGEST_TICK_MINUTES`` (on the quarter hour): the
  daily digest for every user whose own delivery time has come (``/time``,
  ``/timezone``; see ``delivery.py``) and who hasn't had today's; each topic's
  digest is built once per server day and shared by all its recipients.

Users and access (M6)
---------------------
Every private chat that uses the bot is a row of the ``users`` table. The
``access_gate`` (group -1, sees every update) registers a new chat on first
contact in ``"open"`` mode, up to ``MAX_USERS`` (then it answers
``BOT_FULL`` once), or only lets ``ALLOWED_CHAT_IDS`` in ``"allowlist"``
mode; admins (``ADMIN_CHAT_IDS``) always pass. Groups are ignored. ``/start``
greets the user and shows the topic picker (inline buttons, ``t:<key>``
callbacks, each toggle saved at once); ``/topics`` reopens it. A user who
blocks the bot is marked inactive on the next ``Forbidden`` and reactivated
by their next message. ``/pause`` / ``/resume`` stop and restart the daily
digest, ``/stories`` picks 3 or 5 stories per topic (the shared digest is
trimmed per chat at send time, ``pipeline.limit_stories``), ``/forget``
deletes the chat's data, ``/privacy`` says what's kept.

Fair use (M6)
-------------
Chat runs on free tiers shared by everyone, so questions are capped per
user and in total, per server day (``CHAT_QUESTIONS_PER_USER_PER_DAY``,
``CHAT_QUESTIONS_TOTAL_PER_DAY``), and each user's web searches too
(``WEB_SEARCHES_PER_USER_PER_DAY``, inside the global ``DailyCap``). The
counters live in SQLite (``usage``), so restarts don't reset them. Checked
in ``answer_reply`` before a question is queued (a refused question costs
no lock, no "typing…" and no LLM call); counted in ``_answer_locked`` right
before the LLM call, so refused and queue-full questions never count.
Admins are counted but never limited, and ``/stats`` (admins only; anyone
else gets the unknown-command reply) shows the day's numbers. Digests use a
separate client and model and are never checked against these caps.

A digest is sent as a header message and then **one message per story**,
and each story message id is saved in ``story_messages``, so a reply to a
story is answered from that story's articles (``answer_reply``, RAG in
``briefly.chat``). The bot's answers are saved in ``story_messages`` too, so
replying to an answer continues the same conversation.

Concurrency design
------------------
PTB runs handlers and jobs as coroutines on one asyncio event loop. Anything
blocking would freeze the bot (no replies while an ingest runs), so:

* **Blocking work runs in threads.** Ingest, embedding, clustering, the
  Gemini call and every SQLite access go through ``asyncio.to_thread`` and
  the synchronous functions in ``pipeline.py``.
* **SQLite: one short-lived connection per unit of work**, opened and closed
  inside the worker thread (``pipeline.open_db``). A sqlite3 connection must
  stay in the thread that created it, and ``to_thread`` may use a different
  pool thread each time, so no connection is ever kept or shared.
* **Qdrant: one client per process, behind a lock.** Local Qdrant locks its
  folder, so the bot creates a single client in ``post_init`` and closes it
  in ``post_shutdown``. Local mode isn't thread-safe (plain numpy arrays and
  dicts, one sqlite3 connection, no internal locking), so every call goes
  through ``pipeline.LockedQdrant`` and one ``threading.Lock``
  (``BotState.qdrant_lock``, in ``application.bot_data``). The client is
  opened with ``any_thread=True`` because the worker threads aren't the one
  that created it.
* **No overlapping runs.** ``ingest_lock`` (an ``asyncio.Lock``): an ingest
  still running when the next one fires is skipped and logged (APScheduler's
  default ``max_instances=1`` would also skip it; the lock makes it explicit
  and visible). ``digest_lock``: only one digest *build* (find or build,
  not the sending) at a time, so a ``/digest`` during a build waits for it
  and then re-sends the digest just built instead of paying a second LLM
  call, but never waits behind the daily job's send to every user.
* **Slow handlers don't block the others.** PTB processes updates one at a
  time by default (``concurrent_updates=1``), so a ``/digest`` building for
  minutes (or waiting on ``digest_lock``) would hold up every other update.
  Its handler is registered with ``block=False``, so it runs as a background
  task and ``/help`` etc. still answer meanwhile. The text handler (chat
  answers, one Gemini call each) is non-blocking for the same reason. The
  access gate (group -1) stays blocking: it must finish before any other
  handler sees the update.
* **Chat queue.** Per chat, an ``asyncio.Lock``: a question sent while the
  previous answer is being written waits for it (and then sees it in the
  history) instead of running in parallel or being refused. Questions are
  answered in arrival order (``asyncio.Lock`` is FIFO), each as a reply to
  its own message, and "typing…" shows while they wait. Only a flood is
  refused: beyond ``CHAT_MAX_QUEUED_PER_CHAT`` waiting questions (free-tier
  Gemini quota). A plain follow-up (no Reply) that arrives while the queue
  is busy picks its story only once its turn comes, so it continues the
  story being answered ahead of it. At shutdown, PTB's ``Application.stop()``
  waits for pending non-blocking handlers, so a full queue is answered
  before the process exits: a process manager's stop timeout (M6 deploy)
  should allow for a few answers (~1 min each at worst).
* **Flood protection.** Messages of a burst (a digest is ~18) are spaced by
  ``TELEGRAM_SEND_INTERVAL_SECONDS``, and a ``RetryAfter`` is waited out once.
"""
import asyncio
import html
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from qdrant_client import QdrantClient
from telegram import (
    BotCommand,
    BotCommandScopeChat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    ReplyParameters,
    Update,
)
from telegram.constants import ChatAction, ChatType, ParseMode
from telegram.error import Forbidden, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)

from briefly import config, db
from briefly.bot import delivery, pipeline
from briefly.bot.format import format_chat_answer, split_message
from briefly.bot.pipeline import LockedQdrant, OutgoingMessage
from briefly.chat import ChatReply
from briefly.index.store import ensure_collection, get_client
from briefly.llm.client import GeminiClient, LLMClient, LLMError
from briefly.sources import Topic, load_sources
from briefly.web.search import DailyCap, WebSearch, tavily_search

logger = logging.getLogger(__name__)

STATE_KEY = "state"
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
GENERIC_ERROR = "Something went wrong, try again later."
TEXT_HINT = (
    "To ask about a story, swipe left on it (or long-press → Reply) and type your question. "
    "/digest sends today's news, /help lists the commands."
)
NOT_A_STORY = (
    "I can only discuss stories from a digest: reply to a story message (or to one of my answers about it)."
)
EMPTY_QUESTION = "Reply to the story with a question about it."
QUESTION_TOO_LONG = f"That's a long one: please keep questions under {config.CHAT_MAX_QUESTION_CHARS} characters."
CHAT_UNAVAILABLE = "I couldn't answer right now, try again in a minute."
QUEUE_FULL = "I'm still working on your earlier questions; send this one again once they're answered."
TYPING_REFRESH_SECONDS = 4.5  # Telegram shows "typing…" for about 5 s per chat action
BOT_FULL = (
    "Briefly is full right now: it's a small demo with a limited number of users. "
    "Please try again in a few days."
)
OPEN, ALLOWLIST = "open", "allowlist"  # config.ACCESS_MODES
UNKNOWN_COMMAND = "Unknown command. /help lists what I can do."


def user_cap_text() -> str:
    """The reply once a user has asked their questions for the day (config read at call time, for tests)."""
    return (
        f"You've reached today's limit of {config.CHAT_QUESTIONS_PER_USER_PER_DAY} questions. "
        f"It resets at midnight ({config.DIGEST_TIMEZONE}). The daily digest still arrives as usual."
    )


def global_cap_text() -> str:
    """The reply once every user together has used the day's questions (the shared free-tier quota)."""
    return (
        "Briefly has answered its daily maximum of questions (it runs on a small free quota shared by "
        f"everyone); try again tomorrow: the limit resets at midnight ({config.DIGEST_TIMEZONE}). "
        "The daily digest still arrives as usual."
    )

# topic picker: callback data is "t:<topic key>" or "t:done" (Telegram allows 64 bytes)
TOPIC_CALLBACK_PREFIX = "t:"
TOPIC_DONE = "done"
PICKER_TEXT = "Choose the topics for your daily digest (tap to switch one on or off), then tap Done."
KEEP_ONE_TOPIC = "Keep at least one topic."


@dataclass
class PendingTopic:
    """Chats that are owed a topic whose scheduled build failed, with each chat's own count of failed tries.

    Mutable on purpose (it's tick state, not a record): each failing tick
    adds its recipients and bumps every owed chat's count. Counts are per
    chat, so a user who becomes due while the topic is already failing
    gets their own ``DIGEST_BUILD_RETRY_TICKS`` tries instead of inheriting
    the earlier users' count. ``failures`` counts the topic's failed ticks
    (logs); a chat with no entry in ``tries`` counts as ``failures``.
    """

    chats: set[int] = field(default_factory=set)
    failures: int = 0
    tries: dict[int, int] = field(default_factory=dict)

    def tries_of(self, chat_id: int) -> int:
        return self.tries.get(chat_id, self.failures)

    def discard(self, chat_id: int) -> None:
        self.chats.discard(chat_id)
        self.tries.pop(chat_id, None)


@dataclass
class BotState:
    """Everything the handlers and jobs share, stored in ``application.bot_data[STATE_KEY]``.

    ``qdrant``, ``llm``, ``chat_llm`` and ``web_search`` are created in ``post_init`` (not at
    build time), so building the application never opens the Qdrant folder or needs an API
    key; tests can build it and inspect the handlers offline. ``web_cap`` is the global daily
    web search cap (in memory: see ``web.search.DailyCap``).
    """

    db_path: Path
    topics: list[Topic]
    llm_factory: Callable[[], LLMClient]
    qdrant_factory: Callable[[], QdrantClient]
    clock: Callable[[], datetime]
    tz: ZoneInfo
    # access (see ``access_gate``): "open" (anyone, up to max_users) or "allowlist"
    access_mode: str = OPEN
    admin_chat_ids: frozenset[int] = frozenset()  # always pass; flagged in the users table
    allowed_chat_ids: frozenset[int] = frozenset()  # allowlist mode only (admins are allowed too)
    max_users: int = config.MAX_USERS
    default_topics: tuple[str, ...] | None = config.DEFAULT_TOPICS  # None = every topic
    # Access gate cache: active known chat -> when its last_seen_at was last
    # written. A chat in here passes without touching SQLite until the entry is
    # USER_SEEN_UPDATE_MINUTES old. Seeded in post_init; a chat that blocks the
    # bot is dropped, so its next message reaches the database and reactivates it.
    seen: dict[int, datetime] = field(default_factory=dict)
    # chats already told BOT_FULL (in memory): told once, then ignored silently
    turned_away: set[int] = field(default_factory=set)
    # None: the chat shares the digest client (tests, offline runs)
    chat_llm_factory: Callable[[], LLMClient] | None = None
    # None, or a factory returning None: no web search (tests, no TAVILY_API_KEY)
    web_search_factory: Callable[[], WebSearch | None] | None = None
    qdrant_lock: threading.Lock = field(default_factory=threading.Lock)
    ingest_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    digest_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    delivery_lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # one digest tick at a time
    # chats whose digest messages are going out right now (tick or /digest):
    # /forget waits, and a second send to the same chat is skipped
    sending: set[int] = field(default_factory=set)
    # (server day, topic key) -> scheduled recipients whose topic failed to
    # build; retried by the next ticks (in memory: a restart forgets them)
    pending: dict[tuple[date, str], "PendingTopic"] = field(default_factory=dict)
    # chats that /forget'ed since they last registered: a tick already under
    # way skips them (its recipient list was read before the delete)
    forgotten: set[int] = field(default_factory=set)
    pruned_on: date | None = None  # server day of the last chat-history prune (once a day)
    qdrant_client: QdrantClient | None = None  # the real client, closed on shutdown
    qdrant: LockedQdrant | None = None  # what the pipeline uses
    llm: LLMClient | None = None  # digests: patient (retries, long budget)
    chat_llm: LLMClient | None = None  # chat answers: a user is waiting, gives up fast
    web_search: WebSearch | None = None  # chat's web search, None = disabled
    web_cap: DailyCap = field(default_factory=DailyCap)
    # chat queue, per chat id: a lock so one chat's questions are answered one
    # at a time, and how many questions are waiting for it (not counting the
    # one being answered)
    chat_locks: dict[int, asyncio.Lock] = field(default_factory=dict)
    chat_waiting: dict[int, int] = field(default_factory=dict)
    started_at: datetime | None = None  # set in post_init, for /stats' uptime

    def is_admin(self, chat_id: int) -> bool:
        return chat_id in self.admin_chat_ids

    def server_day(self, now: datetime | None = None) -> date:
        """The server's day (``tz``, ``DIGEST_TIMEZONE``) of ``now`` (default: the clock): the usage counters' day."""
        return (now if now is not None else self.clock()).astimezone(self.tz).date()

    def topic(self, key: str) -> Topic | None:
        return next((t for t in self.topics if t.key == key.lower()), None)

    def may_use(self, chat_id: int) -> bool:
        """Open mode: anyone (the cap is checked at registration). Allowlist: allowed chats and admins."""
        if self.access_mode == ALLOWLIST:
            return chat_id in self.allowed_chat_ids or chat_id in self.admin_chat_ids
        return True

    def user_topics(self, user: db.User | None) -> list[Topic]:
        """The topics ``user`` receives, in catalog order: their choice, else the defaults.

        Keys no longer in the catalog (a topic removed from ``sources.yaml``)
        are skipped; if nothing is left, the user gets the defaults rather
        than an empty digest.
        """
        chosen = user.topics if user is not None else None
        if chosen:
            picked = [t for t in self.topics if t.key in chosen]
            if picked:
                return picked
        if self.default_topics is None:
            return list(self.topics)
        # a misconfigured DEFAULT_TOPICS (no catalog key) must not mean "no news"
        return [t for t in self.topics if t.key in self.default_topics] or list(self.topics)


def _state(context: ContextTypes.DEFAULT_TYPE) -> BotState:
    return context.bot_data[STATE_KEY]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_send_time(value: str, tz: ZoneInfo) -> time:
    """``"08:00"`` -> an aware ``time`` in ``tz``."""
    hours, minutes = (int(part) for part in value.split(":"))
    return time(hours, minutes, tzinfo=tz)


def _default_send_time() -> time:
    """``DIGEST_SEND_TIME`` as a naive ``time`` (read at call time, so tests can patch the config)."""
    return parse_send_time(config.DIGEST_SEND_TIME, ZoneInfo("UTC")).replace(tzinfo=None)


def _earliest_build_time() -> time:
    return parse_send_time(config.DIGEST_EARLIEST_BUILD_TIME, ZoneInfo("UTC")).replace(tzinfo=None)


# --- sending ---------------------------------------------------------------


async def send_html(
    bot, chat_id: int, text: str, *, reply_to: int | None = None, sent: list | None = None
) -> list:
    """Send ``text`` (split if over the limit) as HTML without link previews; return the messages.

    ``reply_to``: the first part is sent as a reply to that message (still
    sent if it was deleted meanwhile). On Telegram's flood limit
    (``RetryAfter``) it waits the time asked and retries once; a second
    refusal propagates. Pass ``sent`` (a list) to collect the messages as
    they go out: if a later part fails, the caller still knows which arrived.
    """
    sent = [] if sent is None else sent
    for i, part in enumerate(split_message(text, config.TELEGRAM_MAX_MESSAGE_CHARS)):
        if i:
            await asyncio.sleep(config.TELEGRAM_SEND_INTERVAL_SECONDS)
        options = {"parse_mode": ParseMode.HTML, "link_preview_options": NO_PREVIEW}
        if reply_to is not None and i == 0:
            options["reply_parameters"] = ReplyParameters(message_id=reply_to, allow_sending_without_reply=True)
        try:
            message = await bot.send_message(chat_id, part, **options)
        except RetryAfter as exc:
            wait = exc.retry_after
            seconds = wait.total_seconds() if isinstance(wait, timedelta) else float(wait)
            logger.warning("chat %s: flood limit, retrying in %.0f s", chat_id, seconds)
            await asyncio.sleep(seconds)
            message = await bot.send_message(chat_id, part, **options)
        sent.append(message)
    return sent


async def send_digest_messages(
    bot, state: BotState, chat_id: int, messages: Sequence[OutgoingMessage]
) -> int:
    """Send a topic's messages to one chat, recording each story message; return how many were sent.

    Records are saved even if a later message fails (``finally``), so the
    stories that did arrive can be replied to.
    """
    records: list[tuple[int, int, int]] = []
    count = 0
    try:
        for i, outgoing in enumerate(messages):
            if i:  # space out the burst (Telegram throttles fast senders)
                await asyncio.sleep(config.TELEGRAM_SEND_INTERVAL_SECONDS)
            for message in await send_html(bot, chat_id, outgoing.text):
                count += 1
                if outgoing.story_id is not None:
                    records.append((chat_id, message.message_id, outgoing.story_id))
    finally:
        if records:
            await asyncio.to_thread(pipeline.record_story_messages, state.db_path, records, state.clock())
    return count


async def progress_note(bot, note, build: asyncio.Future, label: str) -> None:
    """Wait up to ``DIGEST_PROGRESS_NOTE_SECONDS`` for ``build``; if it's still running, edit ``note`` once.

    The user otherwise stares at "Building…" for minutes when Gemini is
    overloaded (retries, fallback models). Best effort: an edit failure is
    logged and ignored, and ``asyncio.wait`` never cancels the build.
    """
    done, _ = await asyncio.wait({build}, timeout=config.DIGEST_PROGRESS_NOTE_SECONDS)
    if done:
        return
    try:
        await bot.edit_message_text(
            f"Gemini is busy right now, still working on the {label} digest…",
            chat_id=note.chat_id, message_id=note.message_id,
        )
    except Exception:
        logger.warning("could not edit the progress note in chat %s", note.chat_id, exc_info=True)


async def deliver_topic(
    bot, state: BotState, topic: Topic, chat_ids: Sequence[int], *, notify_chat: int | None = None,
    stories: Mapping[int, int] | None = None,
) -> bool:
    """Today's digest of ``topic`` (re-sent if built, else built now) to every chat in ``chat_ids``.

    Two phases: ``topic_messages`` (find or build, under ``state.digest_lock``)
    then ``send_topic`` (outside the lock), so a ``/digest`` never waits
    behind the daily job's long send to every user, only behind a build.
    Callers must *not* hold ``digest_lock`` (an ``asyncio.Lock`` isn't re-entrant).
    Returns False if the digest couldn't be built. ``stories``: see ``send_topic``.
    """
    messages = await topic_messages(bot, state, topic, notify_chat=notify_chat)
    if messages is None:
        return False
    await send_topic(bot, state, topic, messages, chat_ids, stories=stories)
    return True


async def topic_messages(
    bot, state: BotState, topic: Topic, *, notify_chat: int | None = None, scheduled: bool = False
) -> list[OutgoingMessage] | None:
    """Today's messages for ``topic`` (header + stories), building the digest first if needed; None on failure.

    ``scheduled`` (the tick job): before ``DIGEST_EARLIEST_BUILD_TIME`` (server
    time), if today's digest isn't built yet, the previous server day's
    digest is sent instead of building one in the middle of the night (see
    ``config.DIGEST_EARLIEST_BUILD_TIME``); built as usual if there's none.

    Runs under ``state.digest_lock``: one build at a time, and a second
    caller for the same topic finds the digest the first one just saved
    (``build_today_digest`` re-checks too), so it costs one LLM call per
    topic and day. ``notify_chat`` is the chat that asked (``/digest``): it
    gets a "Building…" note before the LLM call (edited once if the build is
    slow, see ``progress_note``) and a short apology if it fails. The daily
    job passes None and only logs.
    """
    async with state.digest_lock:
        now = state.clock()
        day = now.astimezone(state.tz).date()
        try:
            digest = await asyncio.to_thread(pipeline.find_today_digest, state.db_path, topic.key, now, state.tz)
            if digest is None and scheduled and now.astimezone(state.tz).time() < _earliest_build_time():
                yesterday = day - timedelta(days=1)
                digest = await asyncio.to_thread(
                    pipeline.find_digest_for_day, state.db_path, topic.key, yesterday, state.tz
                )
                if digest is not None:
                    day = yesterday
                    logger.info("%s: before %s, sending the previous day's digest %s",
                                topic.key, config.DIGEST_EARLIEST_BUILD_TIME, digest.id)
            if digest is None:
                note = None
                if notify_chat is not None:
                    note = await bot.send_message(notify_chat, f"Building today's {topic.label} digest…")
                build = asyncio.ensure_future(asyncio.to_thread(
                    pipeline.build_today_digest, state.db_path, state.qdrant, state.llm, topic, now, state.tz
                ))
                if note is not None:
                    await progress_note(bot, note, build, topic.label)
                digest = await build
                if digest is not None:
                    logger.info("%s: digest %s built by model %s", topic.key, digest.id, digest.model)
            return await asyncio.to_thread(pipeline.load_digest_messages, state.db_path, digest, topic.label, day)
        except Exception:
            logger.exception("%s: digest could not be built", topic.key)
            if notify_chat is not None:
                await bot.send_message(
                    notify_chat, f"Couldn't build the {topic.label} digest right now, try again later."
                )
            return None


async def send_topic(
    bot, state: BotState, topic: Topic, messages: Sequence[OutgoingMessage], chat_ids: Sequence[int],
    *, on_delivered: Callable[[int], Awaitable[None]] | None = None,
    stories: Mapping[int, int] | None = None,
) -> list[int]:
    """Send a topic's messages to each chat in turn (no lock held); return the chats that got all of them.

    ``stories`` maps a chat to how many story messages it gets (its
    ``/stories`` choice, ``delivery.user_stories``): ``messages`` is the
    full digest and is trimmed per chat here (``pipeline.limit_stories``),
    so the digest is still built once for everyone. A chat missing from it
    gets every story.

    One chat failing never stops the others. ``on_delivered(chat_id)`` is
    awaited right after each chat's send succeeds (the tick records the
    delivery there, so a restart mid-send doesn't resend to the chats
    already served); it must not raise.

    A chat is in ``state.sending`` while its messages go out: ``/forget``
    waits for it, and a chat that another send is already serving (a tick
    and a ``/digest`` at once) is skipped here rather than sent the digest twice.
    A chat in ``state.forgotten`` (it deleted its data after the caller read
    the recipients) is skipped too.
    """
    delivered: list[int] = []
    for chat_id in chat_ids:
        if chat_id in state.sending:
            logger.info("%s: chat %s is already being sent a digest, skipped", topic.key, chat_id)
            continue
        if chat_id in state.forgotten:
            logger.info("%s: chat %s deleted its data, skipped", topic.key, chat_id)
            continue
        state.sending.add(chat_id)
        mine = pipeline.limit_stories(messages, stories[chat_id]) if stories and chat_id in stories else messages
        try:
            count = await send_digest_messages(bot, state, chat_id, mine)
        except Forbidden:
            # the user blocked the bot (or deleted the chat): stop sending to
            # them until they write again (the access gate reactivates them)
            await mark_unreachable(state, chat_id, topic.key)
            continue
        except Exception:
            # one chat failing (a network error, a DB error while recording)
            # must not stop the other chats and topics
            logger.exception("%s: sending the digest to chat %s failed", topic.key, chat_id)
            continue
        finally:
            state.sending.discard(chat_id)
        logger.info("%s: sent %d messages to chat %s", topic.key, count, chat_id)
        delivered.append(chat_id)
        if on_delivered is not None:
            await on_delivered(chat_id)
    return delivered


async def mark_unreachable(state: BotState, chat_id: int, topic_key: str) -> None:
    """Set the user inactive after a ``Forbidden``; a DB failure is only logged (the send already failed)."""
    state.seen.pop(chat_id, None)  # their next message must reach the DB and reactivate them
    try:
        await asyncio.to_thread(pipeline.deactivate_user, state.db_path, chat_id)
    except Exception:
        logger.exception("%s: chat %s refused the digest, could not mark the user inactive", topic_key, chat_id)
        return
    logger.info("%s: chat %s blocked the bot (Forbidden): user marked inactive", topic_key, chat_id)


# --- access control --------------------------------------------------------


def _bot_username(context: ContextTypes.DEFAULT_TYPE) -> str | None:
    """The bot's @username, or None before ``initialize`` (or with a stub bot in tests)."""
    try:
        return context.bot.username
    except (RuntimeError, AttributeError):
        return None


def addressed_command(text: str | None, bot_username: str | None) -> str | None:
    """The command name of ``text`` if it's meant for this bot, else None.

    ``"/start"`` and ``"/start@ThisBot arg"`` give ``"start"``;
    ``"/start@OtherBot"`` (another bot in the same group) and plain text give
    None. With an unknown username, only commands without a mention count.
    """
    if not text or not text.startswith("/"):
        return None
    name, _, mention = text.split(maxsplit=1)[0][1:].partition("@")
    if mention and (bot_username is None or mention.lower() != bot_username.lower()):
        return None
    return name.lower() or None


async def access_gate(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Let users through (registering new ones); stop everything else before other handlers.

    Registered as a ``TypeHandler(Update, ...)`` in group -1, which runs
    before every other group, so it sees every update (messages, callback
    queries, ...) and a new handler can't forget the check;
    ``ApplicationHandlerStop`` keeps a rejected update from going further.
    The chat id is checked (the user id when an update has no chat; in a
    private chat both are the same).

    * **Private chats only.** Groups and channels are dropped silently, so the
      bot can't be used to spam a group.
    * **Open mode:** a known user passes; an unknown chat is registered on
      first contact (any message or button), unless ``max_users`` users
      exist: then it's told ``BOT_FULL`` once and ignored. Admins always pass.
    * **Allowlist mode:** only ``allowed_chat_ids`` and admins pass; an
      unknown chat gets its chat id on a private ``/start`` (so the owner can
      add it), and silence otherwise.

    Cheap on purpose (it runs for every update): a chat in ``state.seen``
    whose entry is under ``USER_SEEN_UPDATE_MINUTES`` old passes with no
    database access at all; otherwise one short transaction in a worker
    thread (``pipeline.touch_user``) registers it or refreshes ``last_seen_at``.
    If that write fails, chats we already trust (cached, admin, allowlisted)
    still pass, while a new chat in open mode is stopped (fail closed).

    **Fails closed as a whole.** PTB hands an exception raised in group -1
    to the error handlers and then *carries on* with group 0, so any
    unexpected error here (a bug, a failed reply) would let the update reach
    the commands. Every exception other than ``ApplicationHandlerStop`` is
    therefore logged and turned into one.
    """
    if not isinstance(update, Update):
        raise ApplicationHandlerStop
    try:
        await _gate(update, context)
    except ApplicationHandlerStop:
        raise
    except Exception:
        logger.exception("access gate failed (update %s): update stopped", update.update_id)
        raise ApplicationHandlerStop from None


async def _gate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The checks of ``access_gate``: returns to let the update through, raises ``ApplicationHandlerStop`` to stop it."""
    state = _state(context)
    chat, user = update.effective_chat, update.effective_user
    chat_id = chat.id if chat else (user.id if user else None)
    if chat_id is None:
        raise ApplicationHandlerStop
    if chat is not None and chat.type != ChatType.PRIVATE:
        logger.debug("update from %s chat %s: ignored", chat.type, chat_id)
        await _answer_silently(update)  # a button tap in a group: stop the spinner, register nothing
        raise ApplicationHandlerStop
    if not state.may_use(chat_id):
        await _refuse_unlisted(update, context, chat_id)
        raise ApplicationHandlerStop

    now = state.clock()
    last = state.seen.get(chat_id)
    if last is not None and now - last < timedelta(minutes=config.USER_SEEN_UPDATE_MINUTES):
        return
    is_admin = chat_id in state.admin_chat_ids
    trusted = is_admin or state.access_mode == ALLOWLIST or last is not None
    if not trusted and chat_id in state.turned_away:
        # already refused while full: no DB work per message from it (until a
        # restart clears the set, it can't register even if a slot frees up)
        await _answer_silently(update)
        raise ApplicationHandlerStop
    try:
        result = await asyncio.to_thread(
            pipeline.touch_user, state.db_path, chat_id, now,
            is_admin=is_admin, max_users=None if trusted else state.max_users,
            delivered_on=delivery.skip_today_for_new_user(now, _default_send_time(), state.tz),
        )
    except Exception:
        logger.exception("chat %s: could not record the user", chat_id)
        if trusted:
            return
        raise ApplicationHandlerStop
    if result.status == "full":
        await _refuse_full(update, state, chat_id, result.users)
        raise ApplicationHandlerStop
    if result.status == "created":
        state.forgotten.discard(chat_id)  # a user who /forget'ed and came back
        logger.info("new user registered (chat %s, %d/%d)", chat_id, result.users, state.max_users)
    state.seen[chat_id] = now
    state.turned_away.discard(chat_id)


async def _answer_silently(update: Update) -> None:
    """If ``update`` is a button tap, answer it with no text, so the client's button stops spinning.

    For taps the bot refuses (groups, chats not allowed, chats turned away):
    without an answer Telegram shows a spinner on the button for a while.
    """
    if update.callback_query is not None:
        await _answer(update.callback_query)


async def _refuse_unlisted(update: Update, context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    """Allowlist mode, chat not allowed: its chat id on ``/start``, a silent answer to a tap, silence otherwise."""
    logger.info("update from chat %s, not in ALLOWED_CHAT_IDS: ignored", chat_id)
    if update.callback_query is not None:
        await _answer_silently(update)
        return
    message = update.effective_message
    if message is not None and addressed_command(message.text, _bot_username(context)) == "start":
        try:
            await message.reply_text(f"This is a private bot. Your chat id is {chat_id}.")
        except TelegramError:
            logger.warning("could not send chat %s its chat id", chat_id)


async def _refuse_full(update: Update, state: BotState, chat_id: int, users: int) -> None:
    """Open mode at ``max_users``: tell a new chat once (per process), then ignore it silently."""
    logger.info("chat %s refused: the bot is full (%d/%d users)", chat_id, users, state.max_users)
    if chat_id in state.turned_away:
        await _answer_silently(update)
        return
    state.turned_away.add(chat_id)
    message = update.effective_message
    if update.callback_query is not None:
        await _answer(update.callback_query, BOT_FULL, alert=True)
        return
    try:
        if message is not None:
            await message.reply_text(BOT_FULL)
    except TelegramError:
        logger.warning("could not tell chat %s that the bot is full", chat_id)


# --- commands --------------------------------------------------------------


def help_text(state: BotState) -> str:
    keys = ", ".join(t.key for t in state.topics)
    return (
        "<b>Briefly</b> sends a daily digest of the news. Articles about the same story from "
        "several outlets are grouped, summarized once, and annotated with where the sources "
        "agree or differ.\n\n"
        "/digest: today's digest for your topics\n"
        f"/digest &lt;topic&gt;: one topic ({html.escape(keys)})\n"
        "/topics: choose your topics\n"
        f"/stories: how many stories per topic ({' or '.join(str(n) for n in config.STORIES_CHOICES)})\n"
        "/time: when your daily digest arrives (e.g. /time 07:30)\n"
        "/timezone: your timezone (e.g. /timezone Europe/London)\n"
        "/pause, /resume: stop or restart the daily digest\n"
        "/sources: the feeds of each topic\n"
        "/privacy: what I store and who sees it\n"
        "/forget: delete all your data\n"
        "/help: this message\n\n"
        f"By default the digest arrives every day at {config.DIGEST_SEND_TIME} "
        f"({html.escape(config.DIGEST_TIMEZONE)}). Reply to a story message to ask about that story "
        f"(up to {config.CHAT_QUESTIONS_PER_USER_PER_DAY} questions a day, reset at midnight "
        f"{html.escape(config.DIGEST_TIMEZONE)})."
    )


def welcome_text() -> str:
    """The /start greeting: what Briefly does, before the topic picker."""
    return (
        "<b>Welcome to Briefly!</b>\n\n"
        "Every day I send a digest of the top stories in the topics you choose. Each story is "
        "compared across several outlets: one summary, plus where the sources agree and where they differ.\n\n"
        "Reply to any story to ask about it: answers cite their sources and can search the web "
        "when the articles aren't enough.\n\n"
        f"The digest arrives every day at {config.DIGEST_SEND_TIME} "
        f"({html.escape(config.DIGEST_TIMEZONE)}): change it with /time and /timezone. "
        "/help lists the commands."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/help: what the bot does and its commands."""
    await update.effective_message.reply_text(help_text(_state(context)), parse_mode=ParseMode.HTML)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: a short welcome, then the topic picker (a returning user sees their choices ticked).

    The access gate has already registered the user by the time this runs.
    """
    await update.effective_message.reply_text(welcome_text(), parse_mode=ParseMode.HTML)
    await send_topic_picker(update, context)


async def topics_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/topics: the topic picker."""
    await send_topic_picker(update, context)


# --- topic picker ----------------------------------------------------------


def topic_keyboard(topics: Sequence[Topic], selected: Sequence[str]) -> InlineKeyboardMarkup:
    """One toggle button per catalog topic (ticked if selected), then Done."""
    rows = [
        [InlineKeyboardButton(
            f"{'✅' if t.key in selected else '▫️'} {t.label}",
            callback_data=f"{TOPIC_CALLBACK_PREFIX}{t.key}",
        )]
        for t in topics
    ]
    rows.append([InlineKeyboardButton("Done", callback_data=f"{TOPIC_CALLBACK_PREFIX}{TOPIC_DONE}")])
    return InlineKeyboardMarkup(rows)


def topics_confirmation(topics: Sequence[Topic]) -> str:
    """The text that replaces the picker after Done (plain text: labels like "AI & Tech" need no escaping)."""
    labels = ", ".join(t.label for t in topics)
    return f"You'll get: {labels}. Change anytime with /topics. Send /digest to get today's digest now."


def parse_topic_callback(data: str | None, topics: Sequence[Topic]) -> str | None:
    """``"t:ai"`` -> ``"ai"``, ``"t:done"`` -> ``"done"``; anything else (not a catalog key) -> None.

    Callback data comes back from the client and can be forged, so it's
    checked against the catalog (exact match) and never used otherwise.
    """
    if not data or not data.startswith(TOPIC_CALLBACK_PREFIX):
        return None
    value = data[len(TOPIC_CALLBACK_PREFIX):]
    if value == TOPIC_DONE or any(t.key == value for t in topics):
        return value
    return None


async def send_topic_picker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send the picker with the user's current topics ticked (the defaults if never chosen)."""
    state = _state(context)
    user = await asyncio.to_thread(pipeline.get_user, state.db_path, update.effective_chat.id)
    selected = [t.key for t in state.user_topics(user)]
    await update.effective_message.reply_text(PICKER_TEXT, reply_markup=topic_keyboard(state.topics, selected))


async def topic_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the picker: toggle a topic (saved at once) or Done (confirm and close the picker).

    Each toggle is saved immediately rather than kept pending until Done: a
    restart or a forgotten Done loses nothing, and every picker message
    (even an old one) shows and edits the same saved state. Done saves
    nothing: a user who never toggles keeps ``topics`` NULL, so they keep
    getting the defaults, including topics added to the catalog later.
    At least one topic always stays selected.

    The query is always answered (else the button spins for a while):
    first thing when no alert depends on the result (unknown button, Done),
    in a ``finally`` for toggles, so a DB error still stops the spinner.
    Answer and edit failures are only logged (``_answer``, ``_edit_picker``).
    """
    state = _state(context)
    query = update.callback_query
    chat_id = update.effective_chat.id
    choice = parse_topic_callback(query.data, state.topics)
    if choice is None:
        await _answer(query)
        logger.info("chat %s: unknown picker button ignored", chat_id)
        return
    if choice == TOPIC_DONE:
        await _answer(query)
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
        chosen = state.user_topics(user)
        logger.info("chat %s: topics confirmed (%s)", chat_id, ", ".join(t.key for t in chosen))
        await _edit_picker(query.edit_message_text(topics_confirmation(chosen)), chat_id)
        return

    alert, selected = None, None
    try:
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
        current = [t.key for t in state.user_topics(user)]
        if choice in current and len(current) == 1:
            alert = KEEP_ONE_TOPIC
            return
        if choice in current:
            new = [key for key in current if key != choice]
        else:
            new = [t.key for t in state.topics if t.key in current or t.key == choice]
        await asyncio.to_thread(pipeline.save_user_topics, state.db_path, chat_id, new, state.clock())
        selected = new
    finally:
        await _answer(query, alert, alert=alert is not None)
    await _edit_picker(query.edit_message_reply_markup(reply_markup=topic_keyboard(state.topics, selected)), chat_id)


async def _answer(query, text: str | None = None, *, alert: bool = False) -> None:
    """Answer a callback query; a failure is only logged.

    Telegram refuses answers to queries older than ~15 s ("Query is too old",
    e.g. taps queued while the bot was restarting). The user's tap was
    handled anyway, so that must not reach ``on_error`` and its
    "Something went wrong" reply.
    """
    try:
        await query.answer(text, show_alert=alert)
    except TelegramError as exc:
        logger.info("could not answer a button tap: %s", exc)


async def _edit_picker(edit, chat_id: int) -> None:
    """Await an edit of the picker message; a failure (message too old, deleted) is only logged.

    The choice is already saved, so the user loses nothing but the visual update.
    """
    try:
        await edit
    except TelegramError:
        logger.warning("chat %s: could not update the topic picker", chat_id, exc_info=True)


async def stale_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Any other button (e.g. from an older bot version): answer it so the client stops waiting."""
    await _answer(update.callback_query)


async def sources_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/sources: every feed of every topic, as outlet names."""
    blocks = []
    for t in _state(context).topics:
        names = "\n".join(f"• {html.escape(feed.name)}" for feed in t.feeds)
        blocks.append(f"<b>{html.escape(t.label)}</b>\n{names}")
    await send_html(context.bot, update.effective_chat.id, "\n\n".join(blocks))


async def digest_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/digest [topic]: today's digest of the user's topics (or of one topic), built first if needed.

    Without an argument: the user's chosen topics, else the defaults, in
    catalog order. ``/digest <topic>`` works for any catalog topic. Either
    way the user gets their ``/stories`` count per topic.
    """
    state = _state(context)
    chat_id = update.effective_chat.id
    user: db.User | None = None
    if context.args:
        topic = state.topic(context.args[0])
        if topic is None:
            keys = ", ".join(t.key for t in state.topics)
            await update.effective_message.reply_text(f"Unknown topic. Try one of: {keys}.")
            return
        topics = [topic]
    else:
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
        topics = state.user_topics(user)

    if chat_id in state.sending:  # the daily tick is sending this chat its digest right now
        await update.effective_message.reply_text("Your daily digest is being sent right now.")
        return
    if state.digest_lock.locked():  # held only while a digest is being found or built
        await update.effective_message.reply_text("A digest is being built right now; yours follows when it's ready.")
    if context.args:  # read after the busy notes, so they go out without waiting for the DB
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
    stories = {chat_id: delivery.user_stories(user)}
    received = 0
    for topic in topics:
        messages = await topic_messages(context.bot, state, topic, notify_chat=chat_id)
        if messages is not None:
            received += chat_id in await send_topic(
                context.bot, state, topic, messages, [chat_id], stories=stories
            )
    # only a complete /digest replaces today's scheduled one: a topic that
    # failed to build (or to send) leaves the day due, so the tick retries it
    # (topics already received are skipped there: chats_already_sent)
    if received == len(topics) and not context.args:
        await record_manual_digest(state, chat_id)


async def record_manual_digest(state: BotState, chat_id: int) -> None:
    """After a complete ``/digest`` (every one of the user's topics arrived), count today as delivered.

    A failure is only logged.

    Someone who asks at 07:00 shouldn't get the same digest again from the
    08:00 tick. ``/digest <topic>`` doesn't count: the other topics are still due.
    """
    try:
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
        if user is not None:
            day = delivery.local_today(user, state.clock(), state.tz)
            await asyncio.to_thread(pipeline.mark_delivered, state.db_path, [(chat_id, day)])
    except Exception:
        logger.exception("chat %s: could not record the /digest delivery", chat_id)


# --- delivery settings, pause, privacy (M6) ---------------------------------


def _status(state: BotState, user: db.User) -> str:
    return delivery.delivery_status(
        user, state.clock(), default_time=_default_send_time(), default_tz=state.tz,
        tick_minutes=config.DIGEST_TICK_MINUTES,
    )


def _user_time_and_zone(state: BotState, user: db.User) -> tuple[str, str]:
    """The user's effective delivery time and timezone name, for messages."""
    at = delivery.format_hhmm(delivery.user_send_time(user, _default_send_time()))
    zone = delivery.user_zone(user, state.tz)
    return at, getattr(zone, "key", None) or str(zone)


async def _current_user(state: BotState, chat_id: int) -> db.User:
    """The chat's user row; the gate registered it, but a ``/forget`` in between may have removed it."""
    user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
    if user is None:
        now = state.clock()
        await asyncio.to_thread(
            pipeline.touch_user, state.db_path, chat_id, now,
            delivered_on=delivery.skip_today_for_new_user(now, _default_send_time(), state.tz),
        )
        user = await asyncio.to_thread(pipeline.get_user, state.db_path, chat_id)
    return user


async def time_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/time: show the delivery time; /time HH:MM: set it (00:00-23:59, in the user's timezone)."""
    state = _state(context)
    chat_id = update.effective_chat.id
    message = update.effective_message
    if not context.args:
        user = await _current_user(state, chat_id)
        at, zone = _user_time_and_zone(state, user)
        await message.reply_text(
            f"Your daily digest arrives at {at} ({zone}): {_status(state, user)}.\n\n"
            "Change it with /time HH:MM, e.g. /time 07:30 (24-hour clock). Digests go out every "
            f"{config.DIGEST_TICK_MINUTES} minutes, so other times are rounded up (07:05 means 07:15). "
            "/timezone sets your timezone."
        )
        return
    # exactly one HH:MM (24-hour): "/time 7:30 pm" must not quietly mean 07:30
    value = delivery.parse_hhmm(context.args[0]) if len(context.args) == 1 else None
    if value is None:
        await message.reply_text("Please give a time between 00:00 and 23:59, e.g. /time 07:30.")
        return
    text = delivery.format_hhmm(value)
    user = await asyncio.to_thread(pipeline.save_digest_time, state.db_path, chat_id, text, state.clock())
    _, zone = _user_time_and_zone(state, user)
    logger.info("chat %s: delivery time set", chat_id)
    reply = f"Done: your daily digest now arrives at {text} ({zone}): {_status(state, user)}."
    served = delivery.effective_time(value)
    if served != value:
        reply += (
            f"\n\nDigests go out every {config.DIGEST_TICK_MINUTES} minutes, "
            f"so {text} means {delivery.format_hhmm(served)}."
        )
    if user.paused:
        reply += "\n\nYour digest is paused: send /resume to get it again."
    await message.reply_text(reply)


async def timezone_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/timezone: show the timezone and examples; /timezone <IANA name>: set it (validated, any case)."""
    state = _state(context)
    chat_id = update.effective_chat.id
    message = update.effective_message
    examples = ", ".join(config.TIMEZONE_EXAMPLES)
    if not context.args:
        user = await _current_user(state, chat_id)
        at, zone = _user_time_and_zone(state, user)
        await message.reply_text(
            f"Your timezone is {zone}: the digest arrives at {at} local time.\n\n"
            f"Change it with /timezone <name>, e.g. /timezone Europe/London, or tap one below. "
            f"Examples: {examples}.",
            reply_markup=timezone_keyboard(),
        )
        return
    name = delivery.resolve_timezone(context.args[0])
    if name is None:
        await message.reply_text(
            f"I don't know that timezone. Use a name like {examples} "
            "(the list: https://en.wikipedia.org/wiki/List_of_tz_database_time_zones)."
        )
        return
    await message.reply_text(await _set_timezone(state, chat_id, name))


TZ_CALLBACK_PREFIX = "tz:"


def timezone_keyboard() -> InlineKeyboardMarkup:
    """One button per ``config.TIMEZONE_EXAMPLES`` zone (``tz:<IANA name>``, well under the 64-byte callback limit)."""
    names = list(config.TIMEZONE_EXAMPLES)
    rows = [names[i:i + 2] for i in range(0, len(names), 2)]
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(name, callback_data=f"{TZ_CALLBACK_PREFIX}{name}") for name in row] for row in rows]
    )


async def _set_timezone(state: BotState, chat_id: int, name: str) -> str:
    """Store a canonical timezone name; return the confirmation text."""
    user = await asyncio.to_thread(pipeline.save_timezone, state.db_path, chat_id, name, state.clock(), state.tz)
    at, _ = _user_time_and_zone(state, user)
    logger.info("chat %s: timezone set", chat_id)
    return f"Done: your timezone is {name}, the digest arrives at {at}: {_status(state, user)}."


async def timezone_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on a /timezone button: the name is re-validated (callback data comes from the client)."""
    state = _state(context)
    query = update.callback_query
    chat_id = update.effective_chat.id
    name = delivery.resolve_timezone((query.data or "")[len(TZ_CALLBACK_PREFIX):])
    if name is None:
        await _answer(query)
        return
    try:
        text = await _set_timezone(state, chat_id, name)
    finally:
        await _answer(query)
    await _edit_quietly(query.edit_message_text(text), chat_id)


PAUSED_TEXT = (
    "Daily digest paused. Your topics and settings are kept, and /digest and questions still work. "
    "Send /resume to get the daily digest again."
)


async def pause_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pause: no more daily digests until /resume (settings kept; /digest and chat still work)."""
    state = _state(context)
    chat_id = update.effective_chat.id
    await asyncio.to_thread(pipeline.save_paused, state.db_path, chat_id, True, state.clock())
    logger.info("chat %s: daily digest paused", chat_id)
    await update.effective_message.reply_text(PAUSED_TEXT)


async def resume_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/resume: the daily digest again (today's follows at the next tick if its time has passed)."""
    state = _state(context)
    chat_id = update.effective_chat.id
    user = await asyncio.to_thread(pipeline.save_paused, state.db_path, chat_id, False, state.clock())
    at, zone = _user_time_and_zone(state, user)
    logger.info("chat %s: daily digest resumed", chat_id)
    await update.effective_message.reply_text(
        f"Daily digest resumed, at {at} ({zone}): {_status(state, user)}. Send /pause to stop it again."
    )


# /stories: callback data is "stories:<n>", n one of config.STORIES_CHOICES
STORIES_CALLBACK_PREFIX = "stories:"


def stories_keyboard(current: int) -> InlineKeyboardMarkup:
    """One button per ``config.STORIES_CHOICES`` count, the current one ticked."""
    return InlineKeyboardMarkup([[
        InlineKeyboardButton(
            f"{'✅ ' if n == current else ''}{n} stories", callback_data=f"{STORIES_CALLBACK_PREFIX}{n}"
        )
        for n in config.STORIES_CHOICES
    ]])


def parse_stories_callback(data: str | None) -> int | None:
    """``"stories:3"`` -> 3; anything else (not one of ``STORIES_CHOICES``) -> None.

    Callback data comes back from the client and can be forged, so the
    count is checked against the choices (exact match) before it's stored.
    """
    if not data or not data.startswith(STORIES_CALLBACK_PREFIX):
        return None
    value = data[len(STORIES_CALLBACK_PREFIX):]
    return next((n for n in config.STORIES_CHOICES if str(n) == value), None)


def stories_confirmation(n: int) -> str:
    return (
        f"Done: each topic of your digest now shows its top {n} stories, from your next digest. "
        "Change it anytime with /stories."
    )


async def stories_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/stories: how many stories per topic the digest shows, as buttons (the current choice ticked)."""
    state = _state(context)
    user = await _current_user(state, update.effective_chat.id)
    current = delivery.user_stories(user)
    choices = " or ".join(str(n) for n in config.STORIES_CHOICES)
    await update.effective_message.reply_text(
        f"Each topic of your digest shows its top {current} stories (the ones covered by the most outlets). "
        f"How many would you like: {choices}?",
        reply_markup=stories_keyboard(current),
    )


async def stories_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on a /stories button: save the count (re-validated) and replace the buttons with a confirmation.

    The digest itself doesn't change (still built with ``STORIES_PER_TOPIC``
    stories, once per topic and day): sending trims it per chat.
    """
    state = _state(context)
    query = update.callback_query
    chat_id = update.effective_chat.id
    n = parse_stories_callback(query.data)
    if n is None:
        await _answer(query)
        logger.info("chat %s: unknown stories button ignored", chat_id)
        return
    try:
        await asyncio.to_thread(pipeline.save_stories, state.db_path, chat_id, n, state.clock())
    finally:
        await _answer(query)
    logger.info("chat %s: stories per topic set", chat_id)
    await _edit_quietly(query.edit_message_text(stories_confirmation(n)), chat_id)


def privacy_text() -> str:
    """The /privacy statement. Keep it accurate when storage, logging or third parties change."""
    return (
        "<b>Privacy</b>\n\n"
        "<b>What I store</b> about this chat: its chat id, when you joined and last used the bot, "
        "your topics, how many stories per topic you want, your delivery time and timezone, whether the digest is paused, which digest "
        "messages I sent you, your questions and my answers (to keep the conversation going), and "
        "how many questions, AI calls and web searches you used each day (for the daily limits). "
        "No names or usernames.\n\n"
        "<b>Server logs</b> record your chat id and which commands or actions you used, never what "
        f"you write. They are kept for {config.LOG_RETENTION_DAYS} days.\n\n"
        "<b>Who else sees it</b>: your question, the recent conversation about the story and the "
        "articles' text go to Google Gemini to write each answer. This bot uses Gemini's free tier, "
        "where Google may use that content to improve its products. When a web search is needed, "
        "a search query goes to Tavily.\n\n"
        f"<b>How long</b>: questions, answers and the record of sent messages are deleted after "
        f"{config.CHAT_TURN_RETENTION_DAYS} days, the daily usage counts after {config.USAGE_RETENTION_DAYS} "
        "days. The rest stays until you delete it.\n\n"
        "/forget deletes everything stored about this chat in the database at once, except today's "
        "question and search counts, which are kept until the end of the day so the daily limit still applies."
    )


async def privacy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/privacy: what's stored, what goes to third parties, retention, /forget."""
    await update.effective_message.reply_text(privacy_text(), parse_mode=ParseMode.HTML)


FORGET_CALLBACK_PREFIX = "forget:"
FORGET_YES, FORGET_NO = "forget:yes", "forget:no"
FORGET_CONFIRM = (
    "This deletes everything I store about this chat: your topics and delivery settings, the record "
    "of the digests I sent you, your questions and answers, and your usage counts. It can't be undone.\n\n"
    "Today's question and search counts are kept until the end of the day, so the daily limit still applies."
)
FORGOTTEN = "All your data is deleted. Send /start if you want to come back."
FORGET_CANCELLED = "Nothing was deleted."
FORGET_BUSY = "I'm still answering your question or sending your digest: try again once it's done."


async def forget_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/forget: ask for confirmation with two buttons (``forget:yes`` / ``forget:no``)."""
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("Delete everything", callback_data=FORGET_YES),
        InlineKeyboardButton("Cancel", callback_data=FORGET_NO),
    ]])
    await update.effective_message.reply_text(FORGET_CONFIRM, reply_markup=keyboard)


async def forget_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the /forget confirmation: delete the chat's data (yes) or not (no).

    On yes: the user row, story messages and chat turns go in one
    transaction, and the in-memory state about the chat too (gate cache,
    ``turned_away``, chat queue), so the user's next message registers them
    afresh (open mode; in allowlist mode an allowed chat is re-registered the
    same way). Admins can forget too; ``sync_admins`` recreates their row at
    the next start. Refused while a question is being answered or a digest
    is being sent to the chat (``state.sending``): its exchange or story
    messages would be recorded after the delete. The chat goes into
    ``state.forgotten``, so a tick that read its recipients before the
    delete skips it; the gate takes it out when the chat registers again. The buttons are removed afterwards
    (the message is edited), so an old confirmation can't be tapped again.
    """
    state = _state(context)
    query = update.callback_query
    chat_id = update.effective_chat.id
    if query.data == FORGET_NO:
        await _answer(query)
        await _edit_quietly(query.edit_message_text(FORGET_CANCELLED), chat_id)
        return
    if query.data != FORGET_YES:
        await _answer(query)
        return
    if _queue_busy(state, chat_id) or chat_id in state.sending:
        await _answer(query, FORGET_BUSY, alert=True)
        return
    try:
        # today's usage row stays (the daily caps must survive /forget + /start)
        deleted = await asyncio.to_thread(pipeline.forget_user, state.db_path, chat_id, state.server_day())
    finally:
        await _answer(query)
    state.seen.pop(chat_id, None)
    state.turned_away.discard(chat_id)
    state.chat_locks.pop(chat_id, None)
    state.chat_waiting.pop(chat_id, None)
    state.forgotten.add(chat_id)
    for pending in state.pending.values():
        pending.discard(chat_id)
    logger.info(
        "chat %s: data deleted (%d user, %d story messages, %d chat turns, %d usage rows)",
        chat_id, deleted.users, deleted.story_messages, deleted.chat_turns, deleted.usage,
    )
    await _edit_quietly(query.edit_message_text(FORGOTTEN), chat_id)


async def _edit_quietly(edit, chat_id: int) -> None:
    """Await an edit of a bot message; a failure (too old, deleted) is only logged: the action is done."""
    try:
        await edit
    except TelegramError:
        logger.warning("chat %s: could not edit the confirmation message", chat_id, exc_info=True)


def log_text_path(chat_id: int, path: str, story_id: int | None = None) -> None:
    """One INFO line per incoming text message: which path it took (never its content).

    Paths: answered / follow-up (a question goes to the LLM), hint,
    not-a-story, empty, too-long, queue-full. Enough to diagnose "the bot
    didn't answer" from the logs without logging what users write.
    """
    if story_id is None:
        logger.info("chat %s: text -> %s", chat_id, path)
    else:
        logger.info("chat %s: text -> %s (story %s)", chat_id, path, story_id)


async def text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Plain text: a question about a story, or a hint.

    * A reply to a story message (or to an answer about one) asks about that story.
    * A plain message (no Reply) continues the story this chat discussed last,
      if that was within ``CHAT_FOLLOWUP_WINDOW_MINUTES``: users often type a
      follow-up without using Telegram's Reply.
    * Anything else gets a hint explaining how to reply to a story.

    A plain message is resolved at arrival only when the chat's queue is
    idle. Otherwise an answer is in flight and its exchange isn't recorded
    yet: resolving now would pick an older story (or none, giving a hint for
    an obvious follow-up), so the lookup is deferred until the question's
    turn in the queue (``resolve``).
    """
    state = _state(context)
    message = update.effective_message
    chat_id = message.chat_id
    replied = message.reply_to_message
    if replied is None:
        def resolve() -> db.SentStory | None:
            return pipeline.lookup_followup_story(state.db_path, chat_id, state.clock())

        if not _queue_busy(state, chat_id):
            sent = await asyncio.to_thread(resolve)
            if sent is None:
                log_text_path(chat_id, "hint")
                await message.reply_text(TEXT_HINT)
                return
            await answer_reply(update, context, sent, path="follow-up")
            return
        await answer_reply(update, context, None, path="follow-up", resolve=resolve)
        return
    sent = await asyncio.to_thread(pipeline.lookup_story, state.db_path, chat_id, replied.message_id)
    if sent is None:
        log_text_path(chat_id, "not-a-story")
        await message.reply_text(NOT_A_STORY)
        return
    await answer_reply(update, context, sent)


async def keep_typing(bot, chat_id: int) -> None:
    """Show "typing…" until cancelled (the action lasts ~5 s, so it's re-sent).

    Purely cosmetic, so any failure just ends the loop: it must never break
    or delay the answer.
    """
    try:
        while True:
            await bot.send_chat_action(chat_id, ChatAction.TYPING)
            await asyncio.sleep(TYPING_REFRESH_SECONDS)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("chat %s: typing action failed", chat_id, exc_info=True)


def _queue_busy(state: BotState, chat_id: int) -> bool:
    """True if a question of ``chat_id`` is being answered or waiting (a new one would queue)."""
    lock = state.chat_locks.get(chat_id)
    return state.chat_waiting.get(chat_id, 0) > 0 or (lock is not None and lock.locked())


async def answer_reply(
    update: Update, context: ContextTypes.DEFAULT_TYPE, sent: db.SentStory | None, *,
    path: str = "answered", resolve: Callable[[], db.SentStory | None] | None = None,
) -> None:
    """Answer a question about the story ``sent`` and record the exchange.

    ``sent`` may be None if ``resolve`` is given: a blocking lookup (run in a
    thread) that finds the story once the question's turn comes, for plain
    follow-ups that arrived while the queue was busy (see ``text_message``);
    None there means a hint instead of an answer.

    Guards first (empty, too long, queue full), then the per-chat queue: the
    question waits for the chat's lock, so questions of one chat are answered
    in arrival order and each sees the previous answer in its history (the
    exchange is recorded before the lock is released). "typing…" starts
    before the wait, so a queued question doesn't look ignored. The RAG work
    (SQLite, Qdrant, Gemini) runs in a thread; the turns are saved only once
    the answer was sent.

    Questions are never refused for coming too fast (having to resend a
    question is worse than waiting for it); only more than
    ``CHAT_MAX_QUEUED_PER_CHAT`` waiting ones are, to protect the free-tier
    quota from a flood.

    Fair use: before queueing, a chat over its daily question cap (or the
    bot over its global one) gets a polite refusal (``chat_cap_refusal``,
    the fast path: no lock, no "typing…"). The question is only *counted*
    when its answer starts, and the caps are checked again there, atomically
    with the increment (``start_question``), so a question queued at 14/15
    behind another is refused in its turn: the per-user cap is exact.
    """
    state = _state(context)
    message = update.effective_message
    chat_id = message.chat_id
    if sent is None and resolve is None:
        raise ValueError("answer_reply needs a story or a resolver")
    story_id = sent.story.id if sent is not None else None  # None: resolved later
    question = (message.text or "").strip()
    if not question:
        log_text_path(chat_id, "empty", story_id)
        await message.reply_text(EMPTY_QUESTION)
        return
    if len(question) > config.CHAT_MAX_QUESTION_CHARS:
        log_text_path(chat_id, "too-long", story_id)
        await message.reply_text(QUESTION_TOO_LONG)
        return
    refusal = await chat_cap_refusal(state, chat_id)
    if refusal is not None:
        path_name, text = refusal
        log_text_path(chat_id, path_name, story_id)
        await message.reply_text(text)
        return

    lock = state.chat_locks.setdefault(chat_id, asyncio.Lock())
    waiting = state.chat_waiting.get(chat_id, 0)
    # ``locked()`` alone isn't enough: right after a release the lock reads as
    # free while the woken waiter hasn't run yet (it still counts in ``waiting``)
    if waiting >= config.CHAT_MAX_QUEUED_PER_CHAT:
        log_text_path(chat_id, "queue-full", story_id)
        # quoted, so the user sees which question to send again
        await message.reply_text(QUEUE_FULL, do_quote=True)
        return
    ahead = waiting + (1 if lock.locked() else 0)
    asked_at = state.clock()

    typing = asyncio.create_task(keep_typing(context.bot, chat_id))
    try:
        if ahead:
            target = f"story {story_id}" if story_id is not None else "story resolved when its turn comes"
            logger.info("chat %s: text -> queued (%s, %d ahead)", chat_id, target, ahead)
        state.chat_waiting[chat_id] = waiting + 1
        try:
            await lock.acquire()
        finally:  # also on cancellation (shutdown) while waiting
            _leave_queue(state, chat_id)
        try:
            if sent is None:
                sent = await asyncio.to_thread(resolve)
                if sent is None:  # no recent story after all (e.g. the answer ahead failed)
                    log_text_path(chat_id, "hint")
                    await message.reply_text(TEXT_HINT)
                    return
            await _answer_locked(state, context.bot, message, sent, question, asked_at, path, typing)
        finally:
            lock.release()
    finally:
        typing.cancel()


async def chat_cap_refusal(state: BotState, chat_id: int) -> tuple[str, str] | None:
    """``(log path, reply)`` if ``chat_id`` may not ask another question today, else None.

    Admins are never limited (and cost no database read here). One read in a
    worker thread: the chat's counters and the day's totals. A failing read
    lets the question through (fail open): the caps are a soft guard on a
    quota, and a database that can't be read would fail the answer anyway.
    """
    if state.is_admin(chat_id):
        return None
    try:
        mine, everyone = await asyncio.to_thread(pipeline.read_usage, state.db_path, chat_id, state.server_day())
    except Exception:
        logger.exception("chat %s: could not read the usage counters, question let through", chat_id)
        return None
    if mine.questions >= config.CHAT_QUESTIONS_PER_USER_PER_DAY:
        return "user-cap", user_cap_text()
    if everyone.questions >= config.CHAT_QUESTIONS_TOTAL_PER_DAY:
        logger.warning("chat %s: global daily question cap reached (%d)", chat_id, everyone.questions)
        return "global-cap", global_cap_text()
    return None


@dataclass(frozen=True)
class QuestionStart:
    """``start_question``'s verdict: a refusal ``(log path, reply)``, or go ahead with or without web search."""

    refusal: tuple[str, str] | None = None
    allow_web: bool = False


async def start_question(state: BotState, chat_id: int, day: date) -> QuestionStart:
    """Count a question whose answer starts now (1 question, 1 LLM call), if the caps allow it.

    The exact check: the chat's lock is held, and ``pipeline.reserve_question``
    reads the counters and increments them in one ``BEGIN IMMEDIATE``
    transaction, so a question that waited in the queue while the user
    reached the cap is refused here (same messages as ``chat_cap_refusal``,
    no LLM call). The per-user cap is therefore exact. The global cap can
    still be passed by at most the number of answers in flight at the
    moment it's reached: each reserved its slot before the cap was hit, and
    their second (web) calls are counted after.

    Admins are counted but never refused, and may always search. The web
    allowance is the chat's searches so far against
    ``WEB_SEARCHES_PER_USER_PER_DAY`` (the lock keeps another question of
    this chat from taking the last search in between). A failing write is
    logged and the answer goes on, without web search for non-admins (fail
    open on questions, closed on the scarcer search quota).
    """
    admin = state.is_admin(chat_id)
    try:
        status, usage = await asyncio.to_thread(
            pipeline.reserve_question, state.db_path, chat_id, day,
            per_user=None if admin else config.CHAT_QUESTIONS_PER_USER_PER_DAY,
            total=None if admin else config.CHAT_QUESTIONS_TOTAL_PER_DAY,
        )
    except Exception:
        logger.exception("chat %s: could not count the question", chat_id)
        return QuestionStart(allow_web=admin)
    if status == "user-cap":
        return QuestionStart(refusal=("user-cap", user_cap_text()))
    if status == "global-cap":
        logger.warning("chat %s: global daily question cap reached (checked in the queue)", chat_id)
        return QuestionStart(refusal=("global-cap", global_cap_text()))
    return QuestionStart(allow_web=admin or usage.web_searches < config.WEB_SEARCHES_PER_USER_PER_DAY)


async def record_answer_usage(state: BotState, chat_id: int, day: date, reply: ChatReply) -> None:
    """Count what an answer cost beyond its first call: a web search that ran, a second LLM call. Failures are logged."""
    web = int(reply.web_search_ran)
    extra_calls = max(reply.llm_calls - 1, 0)
    if not web and not extra_calls:
        return
    try:
        await asyncio.to_thread(
            pipeline.add_usage, state.db_path, chat_id, day, web_searches=web, llm_calls=extra_calls
        )
    except Exception:
        logger.exception("chat %s: could not count the answer's web search", chat_id)


def _leave_queue(state: BotState, chat_id: int) -> None:
    """One question fewer waiting in ``chat_id``'s queue (the entry is dropped at zero)."""
    left = state.chat_waiting.get(chat_id, 0) - 1
    if left > 0:
        state.chat_waiting[chat_id] = left
    else:
        state.chat_waiting.pop(chat_id, None)


async def _answer_locked(
    state: BotState, bot, message, sent: db.SentStory, question: str, asked_at: datetime,
    path: str, typing: asyncio.Task,
) -> None:
    """The answer itself, called with the chat's lock held: RAG call, send, record.

    ``typing`` is cancelled as soon as the answer is ready (the caller cancels
    it again on every other path; cancelling twice is harmless).

    The question is counted here, right before the LLM call (``start_question``,
    which also re-checks the caps and may refuse it), so a failed answer
    still counts (the call may have used quota); the day is the server day
    at this moment, also for the web search counted after.
    """
    chat_id = message.chat_id
    day = state.server_day()
    start = await start_question(state, chat_id, day)
    if start.refusal is not None:
        typing.cancel()
        path_name, text = start.refusal
        log_text_path(chat_id, path_name, sent.story.id)
        await message.reply_text(text, do_quote=True)  # quoted: the user sees which queued question
        return
    log_text_path(chat_id, path, sent.story.id)
    allow_web = start.allow_web
    try:
        reply = await asyncio.to_thread(
            pipeline.answer_story_question,
            state.db_path, state.qdrant, state.chat_llm or state.llm, sent, question, asked_at,
            web_search=state.web_search, web_cap=state.web_cap, allow_web=allow_web,
        )
    except LLMError as exc:
        logger.error("chat %s: story %s: answer failed: %s", chat_id, sent.story.id, exc)
        if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
            logger.error(
                "chat models rate-limited or out of quota (HTTP 429): chat answers fail until it resets; "
                "digests use %s, never one of the chat models (config.check_chat_models), on their own client",
                config.GEMINI_MODEL,
            )
        # quoted: with several questions queued, the user sees which one failed
        await message.reply_text(CHAT_UNAVAILABLE, do_quote=True)
        return
    finally:
        typing.cancel()
    await record_answer_usage(state, chat_id, day, reply)

    text = format_chat_answer(
        reply.answer, reply.cited_articles, source=reply.source,
        needs_web_search=reply.web_search_unavailable, web_results=reply.web_results_used,
        web_found_nothing=reply.web_search_found_nothing,
    )
    delivered: list = []  # filled part by part, so a failure after part 1 still records part 1
    try:
        await send_html(bot, chat_id, text, reply_to=message.message_id, sent=delivered)
    finally:
        if delivered:
            await record_exchange(state, sent, question, message.message_id, reply.answer, delivered, asked_at)


async def record_exchange(
    state: BotState, sent: db.SentStory, question: str, question_message_id: int,
    answer: str, delivered: Sequence, asked_at: datetime,
) -> None:
    """Save a delivered exchange; a failure is only logged (the user already has the answer).

    Losing it costs the history for the next follow-up and the reply mapping
    of this answer, which is better than an error message after a good answer.
    """
    try:
        await asyncio.to_thread(
            pipeline.record_chat_exchange,
            state.db_path,
            chat_id=sent.chat_id,
            story_id=sent.story.id,
            question=question,
            question_message_id=question_message_id,
            answer=answer,
            answer_message_ids=[m.message_id for m in delivered],
            asked_at=asked_at,
            answered_at=state.clock(),
        )
    except Exception:
        logger.exception("chat %s: story %s: could not record the exchange", sent.chat_id, sent.story.id)


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A command we don't have; ignored if it's addressed to another bot (``/cmd@OtherBot`` in a group)."""
    message = update.effective_message
    if addressed_command(message.text, _bot_username(context)) is None:
        return
    await message.reply_text(UNKNOWN_COMMAND)


# --- admin /stats (M6) -----------------------------------------------------


def _plural(n: int, word: str) -> str:
    """``(1, "chat")`` -> ``"1 chat"``, ``(3, "chat")`` -> ``"3 chats"``."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def _duration(delta: timedelta) -> str:
    """``timedelta`` -> ``"2 d 3 h 12 min"`` (minutes precision; ``"0 min"`` under a minute)."""
    minutes = max(int(delta.total_seconds() // 60), 0)
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    parts = [f"{days} d"] if days else []
    if days or hours:
        parts.append(f"{hours} h")
    parts.append(f"{minutes} min")
    return " ".join(parts)


def stats_text(state: BotState, stats: pipeline.Stats, now: datetime) -> str:
    """The ``/stats`` message (HTML): users, today's chat usage and caps, digests, pending builds, ingest, uptime.

    Pure (no I/O): ``stats`` comes from SQLite (``pipeline.collect_stats``);
    the web search counts and pending builds are in memory (``state``), so
    the web line says "since start" when the bot started today.
    """
    tz = state.tz
    users, usage, articles = stats.users, stats.usage, stats.articles
    zone = html.escape(getattr(tz, "key", None) or str(tz))
    # e.g. "; stories per topic: 3 for 2 users, 5 for 7 users" (NULL counted as the default)
    stories = "; stories per topic: " + ", ".join(
        f"{n} for {_plural(count, 'user')}" for n, count in stats.stories
    ) if stats.stories else ""
    lines = [
        f"<b>Briefly stats</b> ({stats.day.isoformat()}, {zone})",
        "",
        f"<b>Users</b>: {users.total} ({users.active} active, {users.paused} paused); "
        f"today {users.new_today} new, {users.seen_today} seen{stories}",
        f"<b>Questions today</b>: {usage.questions} by {_plural(usage.users, 'user')} "
        f"(global cap {usage.questions}/{config.CHAT_QUESTIONS_TOTAL_PER_DAY}, "
        f"{config.CHAT_QUESTIONS_PER_USER_PER_DAY} per user)",
        f"<b>Chat LLM calls today</b>: {usage.llm_calls}",
    ]
    cap = state.web_cap
    since_start = state.started_at is not None and state.server_day(state.started_at) == stats.day
    lines.append(
        f"<b>Web searches today</b>: {cap.used(now)}/{cap.limit} (general {cap.used(now, general=True)}/"
        f"{cap.general_limit}){' since start' if since_start else ''}; {usage.web_searches} counted per user "
        f"(max {config.WEB_SEARCHES_PER_USER_PER_DAY} each)"
    )
    lines.append("<b>Digests today</b>:" if stats.digests else "<b>Digests today</b>: none built yet")
    for d in stats.digests:
        built = d.created_at.astimezone(tz).strftime("%H:%M")
        lines.append(
            f"• {html.escape(d.topic)}: {html.escape(d.model)}, built {built}, {_plural(d.recipients, 'chat')}"
        )
    if state.pending:
        lines.append("<b>Pending failed builds</b>:")
        for (day, key), pending in sorted(state.pending.items()):
            lines.append(
                f"• {html.escape(key)} ({day.isoformat()}): {_plural(len(pending.chats), 'chat')} waiting, "
                f"{_plural(pending.failures, 'failed tick')}"
            )
    else:
        lines.append("<b>Pending failed builds</b>: none")
    per_topic = ", ".join(f"{html.escape(k)} {n}" for k, n in articles.per_topic.items())
    last = articles.last_fetched_at.astimezone(tz).strftime("%Y-%m-%d %H:%M") if articles.last_fetched_at else "never"
    lines.append(
        f"<b>Articles</b>: {articles.total}{f' ({per_topic})' if per_topic else ''}, "
        f"{articles.fetched_since} fetched today, last fetched {last}"
    )
    if state.started_at is not None:
        started = state.started_at.astimezone(tz).strftime("%Y-%m-%d %H:%M")
        lines.append(f"<b>Uptime</b>: {_duration(now - state.started_at)} (since {started})")
    else:
        lines.append("<b>Uptime</b>: unknown")
    return "\n".join(lines)


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/stats (admins only): today's numbers. Anyone else gets the unknown-command reply, so it stays hidden.

    One worker-thread call with a few aggregate queries (``pipeline.collect_stats``).
    """
    state = _state(context)
    chat_id = update.effective_chat.id
    if not state.is_admin(chat_id):
        await unknown_command(update, context)
        return
    now = state.clock()
    stats = await asyncio.to_thread(pipeline.collect_stats, state.db_path, state.server_day(now), state.tz)
    logger.info("chat %s: /stats", chat_id)
    await update.effective_message.reply_text(stats_text(state, stats, now), parse_mode=ParseMode.HTML)


# --- jobs ------------------------------------------------------------------


async def ingest_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fetch new articles and index them (in a thread); skipped if the previous run isn't done."""
    state = _state(context)
    if state.ingest_lock.locked():
        logger.warning("ingest job: the previous run is still going, this run is skipped")
        return
    async with state.ingest_lock:
        logger.info("ingest job: started")
        try:
            report = await asyncio.to_thread(
                pipeline.ingest_and_index, state.db_path, state.qdrant, state.topics
            )
        except Exception:
            logger.exception("ingest job failed")
        else:
            logger.info(
                "ingest job: %d new articles (%d duplicates, %d without text), %d indexed",
                report.new, report.duplicate, report.no_text, report.indexed,
            )
    await prune_history(state)  # even after a failed ingest: retention doesn't depend on the feeds


async def prune_history(state: BotState) -> None:
    """Delete chat history older than ``CHAT_TURN_RETENTION_DAYS`` and old usage rows, at most once per server day.

    Run from the ingest job (every few hours, so at least once a day) rather
    than a job of its own: a few ``DELETE`` statements don't need their own
    schedule. The two prunes have their own ``try``, so one failing doesn't
    skip the other; ``pruned_on`` is set only once both succeeded, so a
    failure is retried at the next ingest run (re-running the other is harmless).
    """
    now = state.clock()
    today = now.astimezone(state.tz).date()
    if state.pruned_on == today:
        return
    ok = True
    try:
        turns, messages = await asyncio.to_thread(
            pipeline.prune_chat_history, state.db_path, now, config.CHAT_TURN_RETENTION_DAYS
        )
    except Exception:
        logger.exception("pruning the chat history failed")
        ok = False
    else:
        logger.info(
            "retention: deleted %d chat turns and %d story messages older than %d days",
            turns, messages, config.CHAT_TURN_RETENTION_DAYS,
        )
    try:
        usage_rows = await asyncio.to_thread(pipeline.prune_usage, state.db_path, today, config.USAGE_RETENTION_DAYS)
    except Exception:
        logger.exception("pruning the usage counters failed")
        ok = False
    else:
        if usage_rows:
            logger.info("retention: deleted %d usage rows (older than %d days, or of deleted chats' past days)",
                        usage_rows, config.USAGE_RETENTION_DAYS)
    if ok:
        state.pruned_on = today


def topic_recipients(state: BotState, users: Sequence[db.User], topic: Topic) -> list[int]:
    """Chat ids of ``users`` who get ``topic``: the same rule as ``/digest`` (``BotState.user_topics``).

    One rule for both paths, so a stale or empty topic list falls back to the
    defaults here too. ``may_use`` drops users registered in open mode when
    the bot now runs in allowlist mode.
    """
    return [
        u.chat_id for u in users
        if state.may_use(u.chat_id) and any(t.key == topic.key for t in state.user_topics(u))
    ]


async def digest_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """The delivery tick (every ``DIGEST_TICK_MINUTES``): the daily digest for every user now due.

    A user is due when their local time has reached their delivery time and
    they haven't had today's digest (``delivery.is_due``). For each topic,
    the due users who get it are its recipients; a topic nobody due gets is
    skipped before the build, so it costs no LLM call, and an idle tick
    (nobody due) only reads the users table. Each digest is built once per
    topic and server day and shared by all its recipients; before
    ``DIGEST_EARLIEST_BUILD_TIME`` the previous day's is sent instead of
    building (``topic_messages(scheduled=True)``).

    **Crash-safe without duplicates or misses.** Before sending a topic, the
    chats that already have ``story_messages`` rows for that digest are
    skipped (``pipeline.chats_already_sent``, one query per topic), and
    ``last_digest_on`` is written once, at the end of the run, for the chats
    that got (or already had) at least one topic. A crash mid-run therefore
    leaves those chats due: the restarted bot's next tick sends each of them
    only the topics they're missing. Side effect: a topic the user already
    got by ``/digest`` today isn't sent again by the tick. A digest with no
    stories (a bare header) can't be detected and may be sent twice.
    Users are re-read per topic, so one who blocked the bot during the
    previous topic isn't tried again; a chat that ``/forget``s mid-run is
    skipped (``state.forgotten``).

    **A topic that fails to build** (Gemini down) is retried for its
    recipients at the next ticks (``state.pending``, see ``_topic_failed``):
    after ``DIGEST_BUILD_RETRY_TICKS`` failed ticks, or when the server day
    ends, they get a one-line note pointing to ``/digest <topic>`` instead.
    A user who got none of their topics isn't marked, so they're simply due
    again at the next tick; one who got some is marked and owed only the
    failed topic. Pending retries live in memory: a restart drops them.

    Sending is sequential, ``TELEGRAM_SEND_INTERVAL_SECONDS`` apart, so the
    bot stays near 3 messages/s overall, far under Telegram's ~30/s
    broadcast limit; the cost is time (100 users due at once x ~6 messages x
    3 topics is roughly 10-15 minutes). A tick still running when the next
    fires is skipped (``delivery_lock``); the next one catches up.
    ``digest_lock`` is only held while building, so a ``/digest`` meanwhile
    isn't held up by the send.
    """
    state = _state(context)
    if state.delivery_lock.locked():
        logger.info("digest tick: the previous tick is still sending, this one is skipped")
        return
    async with state.delivery_lock:
        await _deliver_due(context.bot, state)


async def _deliver_due(bot, state: BotState) -> None:
    """The work of one ``digest_job`` tick (called with ``delivery_lock`` held)."""
    now = state.clock()
    server_day = now.astimezone(state.tz).date()
    default_time = _default_send_time()
    await _expire_pending(bot, state, server_day)
    marks: dict[int, date] = {}  # chat id -> local day, written at the end of the run
    sent, skipped, any_due = 0, 0, False
    for topic in state.topics:
        try:
            users = await asyncio.to_thread(pipeline.list_active_users, state.db_path)
        except Exception:
            logger.exception("%s: could not list the digest's recipients", topic.key)
            continue
        eligible = {u.chat_id: u for u in users if not u.paused}
        due = [u for u in eligible.values() if delivery.is_due(u, now, default_time=default_time, default_tz=state.tz)]
        due_days = {u.chat_id: delivery.local_today(u, now, state.tz) for u in due}
        any_due = any_due or bool(due)
        recipients = topic_recipients(state, due, topic)
        key = (server_day, topic.key)
        pending = state.pending.get(key)
        if pending is not None:
            # owed from a failed tick: still active, unpaused and getting this topic
            still = set(topic_recipients(state, list(eligible.values()), topic))
            recipients += sorted(c for c in pending.chats if c in still and c not in recipients)
        if not recipients:
            # every idle tick would log this for each topic: INFO only when someone is due
            logger.log(logging.INFO if due else logging.DEBUG, "%s: no recipients, digest not built", topic.key)
            state.pending.pop(key, None)
            skipped += 1
            continue
        messages = await topic_messages(bot, state, topic, scheduled=True)
        if messages is None:
            marks.update(await _topic_failed(bot, state, topic, key, recipients, eligible, now))
            continue
        state.pending.pop(key, None)
        sent += 1
        try:
            already = await asyncio.to_thread(pipeline.chats_already_sent, state.db_path, messages)
        except Exception:
            logger.exception("%s: could not check who already has this digest", topic.key)
            already = set()
        for chat_id in recipients:
            if chat_id in already and chat_id in due_days:
                marks.setdefault(chat_id, due_days[chat_id])  # they have it: the day counts
        todo = [c for c in recipients if c not in already]
        if len(todo) < len(recipients):
            logger.info("%s: %d chats already have this digest, skipped", topic.key, len(recipients) - len(todo))

        async def record(chat_id: int, due_days: dict[int, date] = due_days) -> None:
            if chat_id in due_days:  # a pending retry was due (and recorded) in an earlier tick
                marks.setdefault(chat_id, due_days[chat_id])

        # each chat's /stories count; recipients (due or pending) are all in eligible
        stories = {c: delivery.user_stories(eligible[c]) for c in todo if c in eligible}
        await send_topic(bot, state, topic, messages, todo, on_delivered=record, stories=stories)
    # written once, after every topic: a crash before this leaves the chats due,
    # and the next tick sends each only what it's missing (chats_already_sent)
    try:
        await asyncio.to_thread(pipeline.mark_delivered, state.db_path, sorted(marks.items()))
    except Exception:
        # the digests arrived; the next tick skips the topics they have
        logger.exception("digest tick: could not record the deliveries of %d chats", len(marks))
    logger.log(
        logging.INFO if any_due or state.pending else logging.DEBUG,
        "digest tick: %d/%d topics sent, %d chats served (%d topics skipped, no recipients, %d pending)",
        sent, len(state.topics), len(marks), skipped, len(state.pending),
    )


def build_failed_text(topic: Topic) -> str:
    return f"The {topic.label} digest couldn't be built today; try /digest {topic.key} later."


async def _topic_failed(
    bot, state: BotState, topic: Topic, key: tuple[date, str], recipients: Sequence[int],
    users: dict[int, db.User], now: datetime,
) -> dict[int, date]:
    """A scheduled build failed: owe the topic to ``recipients``, or give up after too many failed ticks.

    Giving up sends each owed chat ``build_failed_text`` (skipping chats
    since paused or forgotten: ``users`` holds the active, unpaused ones)
    and returns ``{chat: local day}`` for them, which the caller records as
    delivered **at the end of its run** with the other chats, so their
    later topics in this run still go out, and a user whose only topic
    failed isn't retried and told again and again (they can ``/digest`` it
    later). Returns ``{}`` while every owed chat still has tries left.
    Counts are per chat (``PendingTopic.tries``): a user who becomes due
    while the topic is already failing starts at one and gets their own
    ``DIGEST_BUILD_RETRY_TICKS`` tries.
    """
    pending = state.pending.setdefault(key, PendingTopic())
    for chat_id in pending.chats | set(recipients):
        pending.tries[chat_id] = pending.tries_of(chat_id) + 1 if chat_id in pending.chats else 1
    pending.chats.update(recipients)
    pending.failures += 1
    given_up = sorted(c for c in pending.chats if pending.tries_of(c) >= config.DIGEST_BUILD_RETRY_TICKS)
    logger.warning(
        "%s: scheduled build failed (tick %d), %d chats waiting, giving up for %d (after %d tries)",
        topic.key, pending.failures, len(pending.chats), len(given_up), config.DIGEST_BUILD_RETRY_TICKS,
    )
    if not given_up:
        return {}
    for chat_id in given_up:
        pending.discard(chat_id)
    if not pending.chats:
        del state.pending[key]
    chats = [c for c in given_up if c in users]
    notified = await _send_build_failed(bot, state, topic, chats)
    return {c: delivery.local_today(users[c], now, state.tz) for c in notified}


async def _expire_pending(bot, state: BotState, server_day: date) -> None:
    """At the server's day change, tell the chats still owed a topic from the previous day, and forget it.

    Chats since paused, deactivated or deleted aren't told.
    """
    stale = [k for k in state.pending if k[0] != server_day]
    if not stale:
        return
    try:
        users = await asyncio.to_thread(pipeline.list_active_users, state.db_path)
    except Exception:
        logger.exception("could not list the users owed a failed topic: notes not sent")
        users = []
    reachable = {u.chat_id for u in users if not u.paused}
    for key in stale:
        pending = state.pending.pop(key)
        topic = state.topic(key[1])
        if topic is not None:
            await _send_build_failed(bot, state, topic, sorted(pending.chats & reachable))


async def _send_build_failed(bot, state: BotState, topic: Topic, chat_ids: Sequence[int]) -> list[int]:
    """Send ``build_failed_text`` to each chat; return those it reached (one failure never stops the others)."""
    reached = []
    for chat_id in chat_ids:
        if chat_id in state.forgotten:
            continue
        try:
            await bot.send_message(chat_id, build_failed_text(topic))
        except Forbidden:
            await mark_unreachable(state, chat_id, topic.key)
            continue
        except Exception:
            logger.exception("%s: could not tell chat %s the build failed", topic.key, chat_id)
            continue
        reached.append(chat_id)
        await asyncio.sleep(config.TELEGRAM_SEND_INTERVAL_SECONDS)
    logger.info("%s: told %d chats the digest couldn't be built", topic.key, len(reached))
    return reached


# --- errors and lifecycle --------------------------------------------------


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log any exception from a handler or job with context; tell the user, without details.

    PTB calls this instead of crashing, so the bot keeps polling. The reply
    is generic on purpose: an exception message can contain internals.
    """
    chat_id = update.effective_chat.id if isinstance(update, Update) and update.effective_chat else None
    update_id = update.update_id if isinstance(update, Update) else None
    job = context.job.name if context.job else None
    logger.error("error (update %s, chat %s, job %s)", update_id, chat_id, job, exc_info=context.error)
    if isinstance(update, Update) and update.effective_message is not None:
        try:
            await update.effective_message.reply_text(GENERIC_ERROR)
        except TelegramError:
            logger.warning("could not send the error reply to chat %s", chat_id)


async def post_init(application: Application) -> None:
    """Open the shared resources once the event loop runs: DB schema and users, the Qdrant client, the LLM."""
    state: BotState = application.bot_data[STATE_KEY]
    state.started_at = state.clock()
    added = await asyncio.to_thread(pipeline.init_database, state.db_path)
    # switch-day fix (see init_users), only on the start that adds last_digest_on
    switch_tz = state.tz if "last_digest_on" in added.get("users", []) else None
    state.seen = await asyncio.to_thread(
        pipeline.init_users, state.db_path, sorted(state.admin_chat_ids), state.clock(), switch_tz
    )
    state.qdrant_client = state.qdrant_factory()
    state.qdrant = LockedQdrant(state.qdrant_client, state.qdrant_lock)
    # create the collection now, once, so two jobs can't race to create it
    await asyncio.to_thread(ensure_collection, state.qdrant)
    state.llm = state.llm_factory()
    state.chat_llm = state.chat_llm_factory() if state.chat_llm_factory is not None else state.llm
    state.web_search = state.web_search_factory() if state.web_search_factory is not None else None
    if state.web_search is None:
        logger.info("chat web search is disabled")
    await set_command_menus(application.bot, state)
    logger.info(
        "bot ready: %d topics, %s access, %d active users (max %d), %d admins",
        len(state.topics), state.access_mode, len(state.seen), state.max_users, len(state.admin_chat_ids),
    )


PUBLIC_COMMANDS = (
    # listed so returning users find it too (Telegram's START button only shows in a new chat)
    BotCommand("start", "Welcome and topic picker"),
    BotCommand("digest", "Today's digest of your topics (or /digest <topic>)"),
    BotCommand("topics", "Choose your topics"),
    BotCommand("stories", "How many stories per topic"),
    BotCommand("time", "When your daily digest arrives (/time 07:30)"),
    BotCommand("timezone", "Your timezone (/timezone Europe/London)"),
    BotCommand("pause", "Stop the daily digest"),
    BotCommand("resume", "Restart the daily digest"),
    BotCommand("sources", "Feeds per topic"),
    BotCommand("privacy", "What is stored and who sees it"),
    BotCommand("forget", "Delete all your data"),
    BotCommand("help", "What this bot does"),
)
ADMIN_COMMANDS = (BotCommand("stats", "Admin: today's usage and digests"),)


async def set_command_menus(bot, state: BotState) -> None:
    """The "/" menu in Telegram clients: the public commands for everyone, plus /stats in each admin's chat.

    The admin menu uses a per-chat scope (``BotCommandScopeChat``), so only
    admins see /stats. Cosmetic, so failures are only logged (one per admin:
    Telegram refuses the scope for a chat that never started the bot).
    A chat removed from ``ADMIN_CHAT_IDS`` keeps /stats in its menu (scoped
    menus are only ever set here, never cleared), but the command itself
    checks the current admin list and refuses it like any unknown command.
    """
    try:
        await bot.set_my_commands(list(PUBLIC_COMMANDS))
    except TelegramError:
        logger.warning("could not set the bot's command menu", exc_info=True)
    for chat_id in sorted(state.admin_chat_ids):
        try:
            await bot.set_my_commands(
                [*PUBLIC_COMMANDS, *ADMIN_COMMANDS], scope=BotCommandScopeChat(chat_id)
            )
        except TelegramError:
            logger.warning("could not set the admin command menu for chat %s", chat_id, exc_info=True)


async def post_shutdown(application: Application) -> None:
    """Close the Qdrant client (releases the storage folder lock).

    Closed through the proxy, so it waits for a Qdrant call still running in
    a worker thread instead of closing the storage under it.
    """
    state: BotState = application.bot_data[STATE_KEY]
    if state.qdrant is not None:
        await asyncio.to_thread(state.qdrant.close)
        state.qdrant_client = state.qdrant = None


def schedule_jobs(application: Application, state: BotState) -> None:
    """Register the ingest jobs (one at start, then every ``INGEST_EVERY_HOURS``) and the digest tick (every ``DIGEST_TICK_MINUTES``, on the quarter hour).

    The tick's first run is the next quarter hour after now (an aware UTC
    datetime: APScheduler's interval trigger then keeps that alignment
    without drift). Users due while the bot was down are caught up by the
    first tick, so no "run on start" is needed.
    """
    interval = timedelta(hours=config.INGEST_EVERY_HOURS)
    application.job_queue.run_repeating(ingest_job, interval=interval, first=interval, name="ingest")
    if config.RUN_INGEST_ON_START:
        # A separate one-off job, not run_repeating(first=delay): jobs are added
        # here, before post_init loads Qdrant and the embedding model, and
        # APScheduler computes a pending interval job's first run when the
        # scheduler starts. On a slow VM the delay had passed by then, so the
        # first run moved a whole interval later. A one-off job that is late
        # still runs (misfire_grace_time=None); ingest_lock prevents overlap.
        application.job_queue.run_once(
            ingest_job,
            when=timedelta(seconds=config.INGEST_FIRST_DELAY_SECONDS),
            name="ingest-on-start",
            job_kwargs={"misfire_grace_time": None},
        )
    tick = timedelta(minutes=config.DIGEST_TICK_MINUTES)
    first_tick = delivery.next_tick(state.clock(), config.DIGEST_TICK_MINUTES)
    application.job_queue.run_repeating(digest_job, interval=tick, first=first_tick, name="daily-digest")


def chat_gemini_client() -> GeminiClient:
    """The chat's Gemini client: Flash-Lite models, one retry per model, short timeouts (``CHAT_*``).

    Separate from the digest client because the trade-offs differ: a digest
    makes ~3 calls a day and can take minutes, so it uses Flash; chat calls
    are many and a user is waiting, so the chat uses Flash-Lite's larger
    free-tier quota (``CHAT_GEMINI_MODEL``), moves to the next model sooner
    and gives up within about a minute.
    """
    return GeminiClient(
        model=config.CHAT_GEMINI_MODEL,
        fallbacks=config.CHAT_GEMINI_FALLBACK_MODELS,
        max_retries=config.CHAT_LLM_MAX_RETRIES,
        timeout_seconds=config.CHAT_LLM_TIMEOUT_SECONDS,
        max_total_seconds=config.CHAT_LLM_MAX_TOTAL_SECONDS,
    )


def build_application(
    token: str,
    *,
    access_mode: str = OPEN,
    admin_chat_ids: Iterable[int] = (),
    allowed_chat_ids: Iterable[int] = (),
    max_users: int = config.MAX_USERS,
    default_topics: Sequence[str] | None = config.DEFAULT_TOPICS,
    db_path: Path = config.DB_PATH,
    topics: list[Topic] | None = None,
    llm_factory: Callable[[], LLMClient] = GeminiClient,
    chat_llm_factory: Callable[[], LLMClient] | None = None,
    web_search_factory: Callable[[], WebSearch | None] | None = None,
    qdrant_factory: Callable[[], QdrantClient] = lambda: get_client(any_thread=True),
    clock: Callable[[], datetime] = _utc_now,
    with_jobs: bool = True,
) -> Application:
    """The configured bot, not yet started (``run_polling`` starts it).

    Building makes no network call and opens nothing: the token is only used
    once polling starts, and Qdrant/the LLM are created in ``post_init``.
    The factories, ``db_path``, ``topics`` and ``clock`` are injectable so
    tests can run handlers with fakes. ``chat_llm_factory`` defaults to
    ``chat_gemini_client``, or to ``llm_factory`` when only that one is given
    (so a test passing a fake LLM never builds a real client).
    ``web_search_factory`` follows the same rule: it defaults to
    ``tavily_search`` (None without ``TAVILY_API_KEY``) only with the real
    LLM, so a test with a fake LLM never searches the web unless it passes one.

    Access: ``access_mode`` is ``"open"`` (anyone, up to ``max_users``) or
    ``"allowlist"`` (``allowed_chat_ids`` and admins only). The defaults are
    literals, not the environment's ``config.ACCESS_MODE`` / ``ADMIN_CHAT_IDS``,
    so a test's result never depends on ``.env``; the CLI passes the config.

    Raises:
        ValueError: unknown ``access_mode``.
    """
    if access_mode not in config.ACCESS_MODES:
        raise ValueError(f"unknown access mode {access_mode!r}: use one of {', '.join(config.ACCESS_MODES)}")
    state = BotState(
        db_path=db_path,
        topics=topics if topics is not None else load_sources(),
        access_mode=access_mode,
        admin_chat_ids=frozenset(admin_chat_ids),
        allowed_chat_ids=frozenset(allowed_chat_ids),
        max_users=max_users,
        default_topics=tuple(default_topics) if default_topics is not None else None,
        llm_factory=llm_factory,
        chat_llm_factory=chat_llm_factory or (chat_gemini_client if llm_factory is GeminiClient else llm_factory),
        web_search_factory=web_search_factory or (tavily_search if llm_factory is GeminiClient else None),
        qdrant_factory=qdrant_factory,
        clock=clock,
        tz=ZoneInfo(config.DIGEST_TIMEZONE),
    )
    application = (
        Application.builder().token(token).post_init(post_init).post_shutdown(post_shutdown).build()
    )
    application.bot_data[STATE_KEY] = state

    # group -1 runs first, for every update type: unknown chats are stopped there
    application.add_handler(TypeHandler(Update, access_gate), group=-1)
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("topics", topics_command))
    application.add_handler(CommandHandler("stories", stories_command))
    application.add_handler(CallbackQueryHandler(topic_callback, pattern=f"^{TOPIC_CALLBACK_PREFIX}"))
    application.add_handler(CallbackQueryHandler(forget_callback, pattern=f"^{FORGET_CALLBACK_PREFIX}"))
    application.add_handler(CallbackQueryHandler(timezone_callback, pattern=f"^{TZ_CALLBACK_PREFIX}"))
    application.add_handler(CallbackQueryHandler(stories_callback, pattern=f"^{STORIES_CALLBACK_PREFIX}"))
    application.add_handler(CallbackQueryHandler(stale_callback))
    application.add_handler(CommandHandler("sources", sources_command))
    application.add_handler(CommandHandler("time", time_command))
    application.add_handler(CommandHandler("timezone", timezone_command))
    application.add_handler(CommandHandler("pause", pause_command))
    application.add_handler(CommandHandler("resume", resume_command))
    application.add_handler(CommandHandler("privacy", privacy_command))
    application.add_handler(CommandHandler("forget", forget_command))
    application.add_handler(CommandHandler("stats", stats_command))  # admins only, checked inside
    # block=False: a build can take minutes; other updates keep being handled meanwhile
    application.add_handler(CommandHandler("digest", digest_command, block=False))
    # block=False: an answer is a Gemini call (seconds to a minute). New
    # messages only: an edited question must not trigger a second answer.
    application.add_handler(
        MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND, text_message, block=False)
    )
    application.add_handler(MessageHandler(filters.COMMAND, unknown_command))
    application.add_error_handler(on_error)

    if with_jobs:
        schedule_jobs(application, state)
    return application


# --- setup mode ------------------------------------------------------------


async def chat_id_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start in setup mode: tell the user their chat id, nothing else."""
    chat_id = update.effective_chat.id
    logger.info("setup mode: /start from chat %s", chat_id)
    await update.effective_message.reply_text(
        f"Your chat id is {chat_id}. Add it to ADMIN_CHAT_IDS in .env (and to ALLOWED_CHAT_IDS "
        "in allowlist mode) and restart the bot."
    )


def build_setup_application(token: str) -> Application:
    """A bot that only answers /start with the chat id (``--allow-any``, to find your id).

    No database, Qdrant, LLM or jobs: it exists only for the first setup.
    """
    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", chat_id_command))
    return application


# --- logging ---------------------------------------------------------------


class RedactingFormatter(logging.Formatter):
    """A log formatter that replaces the bot token with ``<TOKEN>`` everywhere, tracebacks included.

    Telegram API URLs embed the token (``https://api.telegram.org/bot<TOKEN>/getUpdates``),
    and an HTTP error message or traceback can quote the URL. Quieting httpx
    removes the per-request INFO lines; this catches whatever is left.

    ``extra_secrets`` (default: ``TAVILY_API_KEY``) are replaced with
    ``<SECRET>``. The Tavily key only travels in a request header and our
    search errors never quote it, so this is hardening, not a known leak.
    """

    def __init__(self, fmt: str, secret: str | None, extra_secrets: Sequence[str | None] | None = None) -> None:
        super().__init__(fmt)
        self._secret = secret
        extra = (config.TAVILY_API_KEY,) if extra_secrets is None else extra_secrets
        self._extra = tuple(s for s in extra if s)

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if self._secret:
            # also the URL-encoded form (the ":" in "123:ABC" can appear as %3A)
            for variant in (self._secret, self._secret.replace(":", "%3A")):
                text = text.replace(variant, "<TOKEN>")
        for secret in self._extra:
            text = text.replace(secret, "<SECRET>")
        return text
