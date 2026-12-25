"""Tests for briefly.bot.app: handlers and jobs called directly with a stub bot and fake contexts.

No network: the bot is a ``StubBot`` that records calls, updates are built
offline with ``Update.de_json``, the LLM is a FakeLLM and clustering is patched.
``asyncio.sleep`` is patched (and recorded) so flood-protection pauses cost nothing.
"""
import asyncio
import logging
import sqlite3
import threading
from datetime import time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    TypeHandler,
)

from briefly import config, db
from briefly.bot import app, pipeline
from briefly.bot.app import STATE_KEY, BotState
from briefly.bot.format import SOURCE_LABELS, WEB_SEARCH_NOTE
from briefly.bot.pipeline import LockedQdrant, OutgoingMessage
from briefly.chat import answer as chat_answer
from briefly.digest.digest import fake_digest_llm
from briefly.index import store
from briefly.llm.client import FakeLLM, LLMError
from briefly.llm.schemas import ChatAnswer
from briefly.sources import load_sources
from bot_helpers import (
    AI,
    NOW,
    SCIENCE,
    TOKEN,
    StubBot,
    make_callback,
    make_context,
    make_update,
    patch_clusters,
    seed_clusters,
    seed_digest,
)

PARIS = ZoneInfo("Europe/Paris")
REAL_SLEEP = asyncio.sleep
CHAT = 42


# --- fixtures -------------------------------------------------------------------------


@pytest.fixture
def sleeps(monkeypatch):
    """Replace asyncio.sleep with a recorder that only yields to the loop."""
    calls = []

    async def fake_sleep(seconds, *args, **kwargs):
        calls.append(seconds)
        await REAL_SLEEP(0)

    monkeypatch.setattr(app.asyncio, "sleep", fake_sleep)
    return calls


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "bot.sqlite"
    pipeline.init_database(path)
    return path


@pytest.fixture
def seed_conn(db_path):
    conn = db.connect(db_path)
    yield conn
    conn.close()


@pytest.fixture
def state(db_path, sleeps):
    s = BotState(
        db_path=db_path,
        topics=[AI, SCIENCE],
        # allowlist mode: these tests predate open access and check the allowlist behaviour
        access_mode="allowlist",
        allowed_chat_ids=frozenset({CHAT}),
        llm_factory=fake_digest_llm,
        qdrant_factory=lambda: store.get_client(":memory:", any_thread=True),
        clock=lambda: NOW,
        tz=PARIS,
    )
    s.llm = fake_digest_llm()
    return s


@pytest.fixture
def ai_clusters(seed_conn, monkeypatch):
    """Two AI stories ready to be built; science has none."""
    return seed_clusters(seed_conn, monkeypatch, n_stories=2)


def run(coro):
    return asyncio.run(coro)


def story_message_ids(bot, chat_id, db_path):
    """Message ids sent to ``chat_id`` that are recorded as story messages."""
    return [m for m in bot.message_ids(chat_id) if pipeline.lookup_story(db_path, chat_id, m) is not None]


@pytest.fixture
def no_search(monkeypatch):
    """The archive search finds nothing (no Qdrant, no embedding model)."""
    calls = []

    def fake_search(client, query, **kwargs):
        calls.append(query)
        return []

    monkeypatch.setattr(chat_answer, "hybrid_search", fake_search)
    return calls


def map_story(state, seed_conn, message_id=77, chat_id=CHAT):
    """Seed today's AI digest and record ``message_id`` as its first story's message; return the story id."""
    if pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS) is None:
        seed_digest(seed_conn)
    story_id = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS).stories[0].id
    pipeline.record_story_messages(state.db_path, [(chat_id, message_id, story_id)], NOW)
    return story_id


def chat_reply(answer="The answer.", cited=(), used_background=False, *, source="articles",
               needs_web_search=False, search_query=""):
    return ChatAnswer(
        answer=answer, cited_ids=list(cited), used_background=used_background,
        source=source, needs_web_search=needs_web_search, search_query=search_query, web_cited=[],
    )


def labelled(html_answer):
    """A chat answer as sent: the "from the articles" label (chat_reply's source) above it."""
    return f"<b>{SOURCE_LABELS['articles']}</b>\n\n{html_answer}"


# --- addressed_command ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, username, expected",
    [
        ("/start", "ThisBot", "start"),
        ("/start arg1 arg2", None, "start"),
        ("/Start@ThisBot arg", "ThisBot", "start"),
        ("/start@thisbot", "ThisBot", "start"),  # usernames are case-insensitive
        ("/start@OtherBot", "ThisBot", None),
        ("/start@ThisBot", None, None),  # unknown own username: mentions don't count
        ("hello", "ThisBot", None),
        ("", "ThisBot", None),
        (None, "ThisBot", None),
        ("/", "ThisBot", None),
        ("/@ThisBot", "ThisBot", None),
    ],
)
def test_addressed_command(text, username, expected):
    assert app.addressed_command(text, username) == expected


# --- access_gate --------------------------------------------------------------------------


def test_access_gate_lets_allowed_chat_through(state):
    bot = StubBot()

    assert run(app.access_gate(make_update(bot, "/digest", chat_id=CHAT), make_context(bot, state))) is None
    assert bot.sent == []


def test_access_gate_stops_unknown_chat(state):
    bot = StubBot()

    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(make_update(bot, "/digest", chat_id=99), make_context(bot, state)))
    assert bot.sent == []


@pytest.mark.parametrize("text, username", [("/start", None), ("/start@ThisBot", "ThisBot")])
def test_access_gate_private_start_from_unknown_chat_gets_chat_id(state, text, username):
    bot = StubBot(username=username)

    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(make_update(bot, text, chat_id=99), make_context(bot, state)))
    assert bot.texts() == ["This is a private bot. Your chat id is 99."]
    assert bot.sent[0][0] == 99


@pytest.mark.parametrize(
    "text, chat_type, username",
    [
        ("/start", "group", None),
        ("/start", "supergroup", None),
        ("/help", "private", None),
        ("hello", "private", None),
        ("/start@OtherBot", "private", "ThisBot"),
    ],
)
def test_access_gate_unknown_chat_is_otherwise_silent(state, text, chat_type, username):
    bot = StubBot(username=username)

    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(make_update(bot, text, chat_id=-99, chat_type=chat_type), make_context(bot, state)))
    assert bot.sent == []


def test_access_gate_update_without_chat_or_user_is_stopped_silently(state):
    bot = StubBot()

    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(Update(update_id=5), make_context(bot, state)))
    assert bot.sent == []


def test_access_gate_non_update_object_is_stopped(state):
    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(object(), make_context(StubBot(), state)))


def test_access_gate_without_chat_checks_the_user_id(state):
    """An inline query has a user but no chat: the user id is checked against the allowlist."""
    data = {"update_id": 9, "inline_query": {"id": "q", "from": {"id": CHAT, "is_bot": False, "first_name": "A"},
                                             "query": "x", "offset": ""}}
    bot = StubBot()

    assert run(app.access_gate(Update.de_json(data, bot), make_context(bot, state))) is None


def test_access_gate_logs_rejected_chat(state, caplog):
    bot = StubBot()

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"), pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(make_update(bot, "hi", chat_id=99), make_context(bot, state)))
    assert "99" in caplog.text


# --- /start, /help, /topics, /sources ----------------------------------------------------


def test_help_command_lists_commands_and_topics(state):
    bot = StubBot()

    run(app.help_command(make_update(bot, "/help"), make_context(bot, state)))

    (chat_id, text, kwargs), = bot.sent
    assert chat_id == CHAT
    assert kwargs["parse_mode"] == ParseMode.HTML
    for command in ("/digest", "/topics", "/sources", "/help"):
        assert command in text
    assert "/digest &lt;topic&gt;: one topic (ai, science)" in text
    assert config.DIGEST_SEND_TIME in text


def test_topics_command_opens_the_topic_picker(state):
    """/topics now opens the picker (M6): one button per topic, all ticked by default, then Done."""
    bot = StubBot()

    run(app.topics_command(make_update(bot, "/topics"), make_context(bot, state)))

    (_, text, kwargs), = bot.sent
    assert text == app.PICKER_TEXT
    buttons = [(b.text, b.callback_data) for row in kwargs["reply_markup"].inline_keyboard for b in row]
    assert buttons == [("✅ AI & Tech", "t:ai"), ("✅ Science", "t:science"), ("Done", "t:done")]


def test_sources_command_lists_feeds_per_topic(state):
    bot = StubBot()

    run(app.sources_command(make_update(bot, "/sources"), make_context(bot, state)))

    (chat_id, text, kwargs), = bot.sent
    assert chat_id == CHAT
    assert text == "<b>AI &amp; Tech</b>\n• BBC\n• Verge\n\n<b>Science</b>\n• Nature"
    assert kwargs["parse_mode"] == ParseMode.HTML
    assert kwargs["link_preview_options"].is_disabled


# --- /digest --------------------------------------------------------------------------------


def test_digest_with_topic_sends_header_and_stories_and_records_them(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    texts = bot.texts(CHAT)
    assert texts[0] == "Building today's AI & Tech digest…"
    assert "Top 2 stories" in texts[1]
    assert texts[2].startswith("<b>1. ") and texts[3].startswith("<b>2. ")
    assert len(texts) == 4
    assert story_message_ids(bot, CHAT, state.db_path) == bot.message_ids(CHAT)[2:]
    assert state.llm.call_count == 1


def test_digest_story_messages_map_to_their_stories(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    digest = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS)
    ids = bot.message_ids(CHAT)[2:]
    assert [pipeline.lookup_story(state.db_path, CHAT, m).story.id for m in ids] == [s.id for s in digest.stories]


def test_digest_topic_argument_is_case_insensitive(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest AI"), make_context(bot, state, args=["AI"])))

    assert "Top 2 stories" in bot.texts()[1]


def test_digest_without_argument_sends_every_topic(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, state)))

    texts = bot.texts(CHAT)
    assert len(texts) == 6
    assert texts[0] == "Building today's AI & Tech digest…"
    assert texts[1].startswith("<b>AI &amp; Tech</b>") and "Top 2 stories" in texts[1]
    assert texts[4] == "Building today's Science digest…"
    assert texts[5].startswith("<b>Science</b>") and "No stories" in texts[5]
    assert state.llm.call_count == 1  # science had no clusters: no call


def test_digest_unknown_topic_lists_the_topics(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest sport"), make_context(bot, state, args=["sport"])))

    assert bot.texts() == ["Unknown topic. Try one of: ai, science."]
    assert state.llm.call_count == 0


def test_digest_resend_reuses_built_digest(state, ai_clusters):
    bot = StubBot()
    for _ in range(2):
        run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    texts = bot.texts(CHAT)
    assert state.llm.call_count == 1
    assert texts.count("Building today's AI & Tech digest…") == 1
    assert texts[1:4] == texts[4:7]  # same header and stories again
    assert len(story_message_ids(bot, CHAT, state.db_path)) == 4  # both sends recorded


def test_digest_already_built_today_is_sent_without_llm(state, seed_conn):
    seed_digest(seed_conn, stories=((("BBC", True),),))
    state.llm = FakeLLM()
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    assert state.llm.call_count == 0
    assert len(bot.texts()) == 2
    assert bot.texts()[1].startswith("<b>1. Headline 1</b>")


def test_digest_build_failure_apologizes(state, seed_conn, monkeypatch, caplog):
    seed_clusters(seed_conn, monkeypatch)
    state.llm = FakeLLM([LLMError("quota")])
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    assert bot.texts()[-1] == "Couldn't build the AI & Tech digest right now, try again later."
    assert "digest could not be built" in caplog.text
    assert "quota" not in bot.texts()[-1]


def test_digest_waits_for_running_build_and_says_so(state, ai_clusters):
    bot = StubBot()

    async def scenario():
        await state.digest_lock.acquire()
        task = asyncio.create_task(
            app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"]))
        )
        for _ in range(5):
            await REAL_SLEEP(0)
        busy = list(bot.texts())
        state.digest_lock.release()
        await task
        return busy

    busy = run(scenario())

    assert busy == ["A digest is being built right now; yours follows when it's ready."]
    assert any("Top 2 stories" in t for t in bot.texts())


# --- text messages and unknown commands --------------------------------------------------


def test_reply_to_story_message_triggers_the_chat(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("It matters because.")])
    bot = StubBot()

    run(app.text_message(make_update(bot, "why?", reply_to=77), make_context(bot, state)))

    assert state.chat_llm.call_count == 1
    assert bot.texts() == [labelled("It matters because.")]
    assert pipeline.lookup_story(state.db_path, CHAT, bot.message_ids(CHAT)[-1]).story.id == story_id


def test_reply_to_other_message_gets_not_a_story(state):
    bot = StubBot()

    run(app.text_message(make_update(bot, "why?", reply_to=12), make_context(bot, state)))

    assert bot.texts() == [app.NOT_A_STORY]


def test_reply_to_story_message_of_another_chat_gets_not_a_story(state, seed_conn):
    seed_digest(seed_conn)
    story_id = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS).stories[0].id
    pipeline.record_story_messages(state.db_path, [(7, 77, story_id)], NOW)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    run(app.text_message(make_update(bot, "why?", reply_to=77), make_context(bot, state)))

    assert bot.texts() == [app.NOT_A_STORY]
    assert state.chat_llm.call_count == 0


def test_plain_text_gets_hint(state):
    bot = StubBot()

    run(app.text_message(make_update(bot, "hello"), make_context(bot, state)))

    assert bot.texts() == [app.TEXT_HINT]


@pytest.mark.parametrize("text, username", [("/x@OtherBot", "ThisBot"), ("/x@OtherBot", None), ("/x@ThisBot", None)])
def test_unknown_command_for_another_bot_is_ignored(state, text, username):
    bot = StubBot(username=username)

    run(app.unknown_command(make_update(bot, text), make_context(bot, state)))

    assert bot.sent == []


@pytest.mark.parametrize("text, username", [("/x", None), ("/x@ThisBot", "ThisBot")])
def test_unknown_command_for_this_bot_gets_answer(state, text, username):
    bot = StubBot(username=username)

    run(app.unknown_command(make_update(bot, text), make_context(bot, state)))

    assert bot.texts() == ["Unknown command. /help lists what I can do."]


# --- sending: send_html, send_digest_messages, deliver_topic ----------------------------


class FlakyBot(StubBot):
    """Raises ``errors[i]`` on the i-th send_message call (None = succeed)."""

    def __init__(self, errors):
        super().__init__()
        self.errors = list(errors)
        self.attempts = 0

    async def send_message(self, chat_id=None, text=None, **kwargs):
        error = self.errors[self.attempts] if self.attempts < len(self.errors) else None
        self.attempts += 1
        if error is not None:
            raise error
        return await super().send_message(chat_id, text, **kwargs)


def test_send_html_uses_html_without_previews(sleeps):
    bot = StubBot()

    sent = run(app.send_html(bot, CHAT, "<b>hi</b>"))

    assert [m.message_id for m in sent] == bot.message_ids(CHAT)
    _, text, kwargs = bot.sent[0]
    assert text == "<b>hi</b>"
    assert kwargs["parse_mode"] == ParseMode.HTML
    assert kwargs["link_preview_options"].is_disabled


def test_send_html_splits_long_text_with_pauses(sleeps):
    bot = StubBot()
    text = "\n\n".join("word " * 500 for _ in range(4))  # ~10k chars

    sent = run(app.send_html(bot, CHAT, text))

    assert len(sent) == len(bot.sent) >= 3
    assert all(len(t) <= config.TELEGRAM_MAX_MESSAGE_CHARS for t in bot.texts())
    assert sleeps == [config.TELEGRAM_SEND_INTERVAL_SECONDS] * (len(sent) - 1)


RETRY_AFTER_DEPRECATION = "ignore:.*retry_after.*:DeprecationWarning"  # PTB 22 warns on the int form


@pytest.mark.filterwarnings(RETRY_AFTER_DEPRECATION)
@pytest.mark.parametrize("retry_after", [3, timedelta(seconds=3)])
def test_send_html_retry_after_waits_and_retries_once(sleeps, retry_after):
    bot = FlakyBot([RetryAfter(retry_after)])

    sent = run(app.send_html(bot, CHAT, "hello"))

    assert len(sent) == 1
    assert bot.attempts == 2
    assert sleeps == [3.0]


@pytest.mark.filterwarnings(RETRY_AFTER_DEPRECATION)
def test_send_html_second_retry_after_propagates(sleeps):
    bot = FlakyBot([RetryAfter(1), RetryAfter(1)])

    with pytest.raises(RetryAfter):
        run(app.send_html(bot, CHAT, "hello"))
    assert bot.attempts == 2


def test_send_digest_messages_pauses_between_messages(state, sleeps):
    bot = StubBot()
    messages = [OutgoingMessage("header"), OutgoingMessage("one"), OutgoingMessage("two")]

    count = run(app.send_digest_messages(bot, state, CHAT, messages))

    assert count == 3
    assert sleeps == [config.TELEGRAM_SEND_INTERVAL_SECONDS] * 2


def test_send_digest_messages_records_delivered_stories_even_if_a_later_one_fails(state, seed_conn, sleeps):
    seed_digest(seed_conn, stories=((("BBC", True),), (("Verge", True),)))
    s1, s2 = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS).stories
    bot = FlakyBot([None, None, TelegramError("blocked")])
    messages = [OutgoingMessage("header"), OutgoingMessage("one", s1.id), OutgoingMessage("two", s2.id)]

    with pytest.raises(TelegramError):
        run(app.send_digest_messages(bot, state, CHAT, messages))

    first_story_message = bot.message_ids(CHAT)[1]
    assert pipeline.lookup_story(state.db_path, CHAT, first_story_message).story.id == s1.id


@pytest.mark.parametrize("error", [TelegramError("Forbidden: bot was blocked"), RuntimeError("db is locked")])
def test_deliver_topic_continues_when_one_chat_fails(state, ai_clusters, caplog, error):
    bot = StubBot(fail_for={1: error})

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        ok = run(app.deliver_topic(bot, state, AI, [1, 2, 3]))

    assert ok is True
    assert bot.texts(1) == []
    for chat in (2, 3):
        assert len(bot.texts(chat)) == 3  # header + 2 stories
        assert len(story_message_ids(bot, chat, state.db_path)) == 2
    assert "chat 1 failed" in caplog.text


def test_deliver_topic_without_notify_chat_sends_no_building_note(state, ai_clusters):
    bot = StubBot()

    run(app.deliver_topic(bot, state, AI, [CHAT]))

    assert not any(t.startswith("Building") for t in bot.texts())


def test_deliver_topic_build_failure_returns_false_and_sends_nothing(state, seed_conn, monkeypatch):
    seed_clusters(seed_conn, monkeypatch)
    state.llm = FakeLLM([LLMError("down")])
    bot = StubBot()

    assert run(app.deliver_topic(bot, state, AI, [1, 2])) is False
    assert bot.sent == []


# --- jobs ------------------------------------------------------------------------------


def test_ingest_job_runs_pipeline_and_logs_report(state, monkeypatch, caplog):
    calls = []

    def fake_ingest(db_path, qdrant, topics):
        calls.append((db_path, qdrant, topics))
        return pipeline.IngestReport(new=3, duplicate=1, no_text=0, indexed=3)

    monkeypatch.setattr(app.pipeline, "ingest_and_index", fake_ingest)
    state.qdrant = "QDRANT"

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(app.ingest_job(make_context(StubBot(), state)))

    assert calls == [(state.db_path, "QDRANT", state.topics)]
    assert "3 new articles" in caplog.text
    assert not state.ingest_lock.locked()


def test_ingest_job_skips_when_previous_run_still_going(state, monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(app.pipeline, "ingest_and_index", lambda *a: calls.append(a))

    async def scenario():
        async with state.ingest_lock:
            await app.ingest_job(make_context(StubBot(), state))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        run(scenario())

    assert calls == []
    assert "skipped" in caplog.text


def test_ingest_job_overlapping_runs_only_one_executes(state, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow_ingest(*args):
        calls.append(args)
        started.set()
        release.wait(timeout=5)
        return pipeline.IngestReport(0, 0, 0, 0)

    monkeypatch.setattr(app.pipeline, "ingest_and_index", slow_ingest)
    context = make_context(StubBot(), state)

    async def scenario():
        first = asyncio.create_task(app.ingest_job(context))
        await asyncio.to_thread(started.wait, 5)
        await app.ingest_job(context)  # returns at once: skipped
        release.set()
        await first

    run(scenario())

    assert len(calls) == 1


def test_ingest_job_failure_is_logged_not_raised(state, monkeypatch, caplog):
    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(app.pipeline, "ingest_and_index", boom)

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.ingest_job(make_context(StubBot(), state)))

    assert "ingest job failed" in caplog.text
    assert not state.ingest_lock.locked()


def register_users(state, *chat_ids):
    for chat_id in chat_ids:
        pipeline.touch_user(state.db_path, chat_id, NOW)


def test_digest_job_sends_every_topic_to_every_allowed_chat(state, ai_clusters):
    state.allowed_chat_ids = frozenset({1, 2})
    register_users(state, 1, 2)  # recipients are users now (no topics chosen: every topic)
    bot = StubBot()

    run(app.digest_job(make_context(bot, state)))

    for chat in (1, 2):
        texts = bot.texts(chat)
        assert len(texts) == 4  # AI header + 2 stories, then the empty science header
        assert texts[0].startswith("<b>AI &amp; Tech</b>")
        assert texts[3].startswith("<b>Science</b>") and "No stories" in texts[3]
        assert len(story_message_ids(bot, chat, state.db_path)) == 2
    assert not any(t.startswith("Building") for t in bot.texts())
    assert state.llm.call_count == 1


def test_digest_job_without_allowed_chats_sends_nothing(state, ai_clusters):
    state.allowed_chat_ids = frozenset()
    register_users(state, 1)  # a user, but not allowed in allowlist mode
    bot = StubBot()

    run(app.digest_job(make_context(bot, state)))

    assert bot.sent == []
    assert state.llm.call_count == 0


def test_digest_job_one_failing_topic_does_not_stop_the_next(state, seed_conn, monkeypatch):
    patch_clusters(monkeypatch, {})  # nothing to build anywhere

    def failing_find(db_path, topic, now, tz):
        if topic == "ai":
            raise RuntimeError("db error")
        return None

    monkeypatch.setattr(app.pipeline, "find_today_digest", failing_find)
    register_users(state, CHAT)
    bot = StubBot()

    run(app.digest_job(make_context(bot, state)))

    assert len(bot.texts(CHAT)) == 1
    assert bot.texts(CHAT)[0].startswith("<b>Science</b>")


# --- on_error ------------------------------------------------------------------------------


def test_on_error_replies_generically_and_logs(state, caplog):
    bot = StubBot()
    update = make_update(bot, "/digest")
    context = make_context(bot, state, error=ValueError("internal detail /secret/path"))

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.on_error(update, context))

    assert bot.texts() == [app.GENERIC_ERROR]
    record = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert record.exc_info[0] is ValueError
    assert f"chat {CHAT}" in record.getMessage()


def test_on_error_from_job_only_logs(state, caplog):
    bot = StubBot()
    context = make_context(bot, state, error=RuntimeError("x"), job=SimpleNamespace(name="ingest"))

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.on_error(None, context))

    assert bot.sent == []
    assert "job ingest" in caplog.text


def test_on_error_reply_failure_is_swallowed(state, caplog):
    bot = StubBot(fail_for={CHAT: TelegramError("blocked")})
    context = make_context(bot, state, error=ValueError("x"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        run(app.on_error(make_update(bot, "hi"), context))

    assert "could not send the error reply" in caplog.text


# --- post_init / post_shutdown --------------------------------------------------------------


class ClientSpy:
    """Wraps a real in-memory Qdrant client and records ``close``."""

    def __init__(self):
        self.real = store.get_client(":memory:", any_thread=True)
        self.closed = False

    def close(self):
        self.closed = True
        self.real.close()

    def __getattr__(self, name):
        return getattr(self.real, name)


def lifecycle_app(state, bot):
    return SimpleNamespace(bot_data={STATE_KEY: state}, bot=bot)


def test_post_init_opens_resources_and_sets_menu(state, tmp_path):
    spy = ClientSpy()
    state.db_path = tmp_path / "fresh" / "bot.sqlite"
    state.qdrant_factory = lambda: spy
    state.llm, state.llm_factory = None, lambda: FakeLLM(model="from-factory")
    bot = StubBot()

    try:
        run(app.post_init(lifecycle_app(state, bot)))

        assert state.db_path.exists()
        assert state.qdrant_client is spy
        assert isinstance(state.qdrant, LockedQdrant)
        assert spy.real.collection_exists(config.COLLECTION)  # ensure_collection ran
        assert state.llm.model == "from-factory"
        assert [c.command for c in bot.commands] == [
            "start", "digest", "topics", "stories", "time", "timezone", "pause", "resume", "sources", "privacy", "forget", "help",
        ]
    finally:
        spy.real.close()


def test_post_init_survives_set_my_commands_failure(state, caplog):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    bot = StubBot(set_commands_error=TelegramError("timed out"))

    try:
        with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
            run(app.post_init(lifecycle_app(state, bot)))
        assert state.qdrant is not None
        assert "command menu" in caplog.text
    finally:
        spy.real.close()


def test_post_shutdown_closes_client_through_the_lock(state):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    bot = StubBot()
    application = lifecycle_app(state, bot)
    run(app.post_init(application))

    run(app.post_shutdown(application))

    assert spy.closed
    assert state.qdrant is None and state.qdrant_client is None


def test_post_shutdown_without_client_is_a_no_op(state):
    run(app.post_shutdown(lifecycle_app(state, StubBot())))

    assert state.qdrant is None


# --- build_application / schedule_jobs ---------------------------------------------------------


def never_called():
    raise AssertionError("factories must not run at build time")


def build(db_path, **kwargs):
    return app.build_application(
        TOKEN, allowed_chat_ids=[1, 2], db_path=db_path, topics=[AI, SCIENCE],
        llm_factory=never_called, qdrant_factory=never_called, **kwargs,
    )


def test_build_application_opens_nothing(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)

    state = application.bot_data[STATE_KEY]
    assert state.allowed_chat_ids == frozenset({1, 2})
    assert state.qdrant is None and state.llm is None
    assert not (tmp_path / "x.sqlite").exists()


def test_build_application_gate_runs_first_and_blocks(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)

    (gate,) = application.handlers[-1]
    assert isinstance(gate, TypeHandler)
    assert gate.callback is app.access_gate
    assert gate.block  # PTB's default (a truthy DEFAULT_TRUE sentinel)
    assert min(application.handlers) == -1


def test_build_application_digest_handler_is_non_blocking(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)

    handlers = {cmd: h for h in application.handlers[0] if isinstance(h, CommandHandler) for cmd in h.commands}
    assert handlers["digest"].block is False
    assert handlers["help"].block
    assert handlers["start"].callback is app.start_command
    assert handlers["help"].callback is app.help_command


def test_build_application_unknown_command_handler_comes_last(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)

    last = application.handlers[0][-1]
    assert isinstance(last, MessageHandler)
    assert last.callback is app.unknown_command


def test_build_application_registers_error_handler(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)

    assert app.on_error in application.error_handlers


def test_build_application_without_jobs_schedules_nothing(tmp_path):
    assert build(tmp_path / "x.sqlite", with_jobs=False).job_queue.jobs() == ()


def test_build_application_with_jobs_schedules_ingest_and_digest(tmp_path):
    application = build(tmp_path / "x.sqlite")

    assert {job.name for job in application.job_queue.jobs()} == {"ingest", "ingest-on-start", "daily-digest"}


def test_parse_send_time_is_aware_in_the_timezone():
    assert app.parse_send_time("08:05", PARIS) == time(8, 5, tzinfo=PARIS)


# --- RedactingFormatter ---------------------------------------------------------------------


def format_record(formatter, message, exc_info=None):
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, message, None, exc_info)
    return formatter.format(record)


def test_redacting_formatter_masks_token():
    formatter = app.RedactingFormatter("%(message)s", TOKEN)

    text = format_record(formatter, f"GET https://api.telegram.org/bot{TOKEN}/getMe failed")

    assert TOKEN not in text
    assert "bot<TOKEN>/getMe" in text


def test_redacting_formatter_masks_url_encoded_token():
    encoded = TOKEN.replace(":", "%3A")
    formatter = app.RedactingFormatter("%(message)s", TOKEN)

    text = format_record(formatter, f"url=https://x.example/?t={encoded}")

    assert encoded not in text
    assert "<TOKEN>" in text


def test_redacting_formatter_masks_token_in_traceback():
    formatter = app.RedactingFormatter("%(message)s", TOKEN)
    try:
        raise RuntimeError(f"bad token {TOKEN}")
    except RuntimeError:
        import sys

        text = format_record(formatter, "failed", sys.exc_info())

    assert "RuntimeError" in text
    assert TOKEN not in text


def test_redacting_formatter_without_secret_leaves_text_alone():
    formatter = app.RedactingFormatter("%(message)s", None)

    assert format_record(formatter, "plain 123:abc") == "plain 123:abc"


# --- reply-to-story chat (M4 step 2) ---------------------------------------------------------


class Clock:
    """A settable clock for ``BotState.clock``."""

    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock(state):
    state.clock = Clock()
    return state.clock


def ask(bot, state, text="Why does it matter?", *, reply_to=77, update_id=1):
    run(app.text_message(make_update(bot, text, reply_to=reply_to, update_id=update_id), make_context(bot, state)))


def chat_turns(seed_conn, story_id, chat_id=CHAT):
    return [(t.role, t.text, t.message_id) for t in db.get_chat_turns(seed_conn, chat_id, story_id, 50)]


def test_chat_answer_sent_as_html_reply_to_the_question(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("A <b> & answer.")])
    bot = StubBot()

    ask(bot, state, update_id=1)

    ((chat_id, text, kwargs),) = bot.sent
    assert chat_id == CHAT
    assert text == labelled("A &lt;b&gt; &amp; answer.")
    assert kwargs["parse_mode"] == ParseMode.HTML
    assert kwargs["link_preview_options"].is_disabled
    assert kwargs["reply_parameters"].message_id == 501  # the question's message id
    assert kwargs["reply_parameters"].allow_sending_without_reply is True


def test_chat_answer_includes_source_links_of_cited_articles(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    story = pipeline.lookup_story(state.db_path, CHAT, 77).story
    state.chat_llm = FakeLLM([chat_reply("Answer.", cited=story.article_ids)])
    bot = StubBot()

    ask(bot, state)

    text = bot.texts()[0]
    assert "<i>Sources:</i>" in text
    assert text.count("<a href=") == 2  # BBC and Verge
    assert story_id == story.id


def test_chat_records_question_and_answer_turns(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("Plain & simple.")])
    bot = StubBot()

    ask(bot, state, "  Why?  ", update_id=1)

    answer_id = bot.message_ids(CHAT)[0]
    assert chat_turns(seed_conn, story_id) == [("user", "Why?", 501), ("assistant", "Plain & simple.", answer_id)]


def test_chat_answer_message_is_mapped_to_the_story(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    ask(bot, state)

    assert pipeline.lookup_story(state.db_path, CHAT, bot.message_ids(CHAT)[0]).story.id == story_id


def test_chat_shows_typing_while_answering(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    ask(bot, state)

    assert bot.actions and all(a == (CHAT, ChatAction.TYPING) for a in bot.actions)


def test_chat_typing_failure_does_not_break_the_answer(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("Still here.")])
    bot = StubBot(action_error=TelegramError("action refused"))

    ask(bot, state)

    assert bot.texts() == [labelled("Still here.")]


def test_chat_follow_up_reply_to_the_answer_uses_the_history(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("NASA built it."), chat_reply("It cost $10bn.")])
    bot = StubBot()
    ask(bot, state, "Who built it?", update_id=1)
    answer_id = bot.message_ids(CHAT)[0]

    ask(bot, state, "And the cost?", reply_to=answer_id, update_id=2)

    second_prompt = state.chat_llm.calls[1].prompt
    assert '<turn role="user">Who built it?</turn>\n<turn role="assistant">NASA built it.</turn>' in second_prompt
    assert second_prompt.endswith("<question>And the cost?</question>\n")
    assert bot.texts() == [labelled("NASA built it."), labelled("It cost $10bn.")]
    assert [t[0] for t in chat_turns(seed_conn, story_id)] == ["user", "assistant", "user", "assistant"]


@pytest.mark.parametrize("text", ["   ", "\n\t"])
def test_chat_empty_question_is_refused_without_llm(state, seed_conn, no_search, text):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    ask(bot, state, text)

    assert bot.texts() == [app.EMPTY_QUESTION]
    assert state.chat_llm.call_count == 0


def test_chat_too_long_question_is_refused(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    ask(bot, state, "x" * (config.CHAT_MAX_QUESTION_CHARS + 1))

    assert bot.texts() == [app.QUESTION_TOO_LONG]
    assert str(config.CHAT_MAX_QUESTION_CHARS) in app.QUESTION_TOO_LONG
    assert state.chat_llm.call_count == 0


def test_chat_question_at_the_length_limit_is_answered(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    ask(bot, state, "x" * config.CHAT_MAX_QUESTION_CHARS)

    assert state.chat_llm.call_count == 1


def test_chat_questions_of_two_chats_are_independent(state, seed_conn, no_search):
    state.allowed_chat_ids = frozenset({CHAT, 43})
    map_story(state, seed_conn)
    map_story(state, seed_conn, chat_id=43)
    state.chat_llm = FakeLLM([chat_reply("A."), chat_reply("B.")])
    bot = StubBot()
    ask(bot, state, update_id=1)

    run(app.text_message(make_update(bot, "q", chat_id=43, reply_to=77, update_id=2), make_context(bot, state)))

    assert bot.texts(43) == [labelled("B.")]


def test_chat_lock_serialises_questions_of_one_chat(state, seed_conn, no_search):
    """A second question waits for the first answer, then sees it in its history."""
    map_story(state, seed_conn)
    started, release = threading.Event(), threading.Event()
    answers = iter(["First answer.", "Second answer."])

    def responder(prompt, schema, system):
        started.set()
        release.wait(5)
        return chat_reply(next(answers))

    state.chat_llm = FakeLLM(responder)
    bot = StubBot()

    async def scenario():
        first = asyncio.create_task(app.text_message(make_update(bot, "One?", reply_to=77, update_id=1),
                                                     make_context(bot, state)))
        await asyncio.to_thread(started.wait, 5)
        second = asyncio.create_task(app.text_message(make_update(bot, "Two?", reply_to=77, update_id=2),
                                                      make_context(bot, state)))
        for _ in range(20):
            await REAL_SLEEP(0)
        calls_while_first_runs = state.chat_llm.call_count
        release.set()
        await asyncio.gather(first, second)
        return calls_while_first_runs

    calls_while_first_runs = run(scenario())

    assert calls_while_first_runs == 1
    assert bot.texts() == [labelled("First answer."), labelled("Second answer.")]
    assert '<turn role="assistant">First answer.</turn>' in state.chat_llm.calls[1].prompt


def test_chat_llm_error_says_unavailable_and_records_nothing(state, seed_conn, no_search, caplog):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([LLMError("all models failed: 503 secret detail")])
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        ask(bot, state)

    assert bot.texts() == [app.CHAT_UNAVAILABLE]
    assert chat_turns(seed_conn, story_id) == []
    assert pipeline.lookup_story(state.db_path, CHAT, bot.message_ids(CHAT)[0]) is None
    assert "answer failed" in caplog.text


def test_chat_record_failure_after_send_is_logged_not_shown(state, seed_conn, no_search, monkeypatch, caplog):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("Delivered.")])

    def broken_record(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "record_chat_exchange", broken_record)
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        ask(bot, state)

    assert bot.texts() == [labelled("Delivered.")]
    assert "could not record the exchange" in caplog.text


def test_chat_partial_send_failure_records_the_delivered_part(state, seed_conn, no_search, monkeypatch):
    story_id = map_story(state, seed_conn)
    monkeypatch.setattr(config, "TELEGRAM_MAX_MESSAGE_CHARS", 60)
    long_answer = "\n\n".join(f"Paragraph {i} has a few words in it." for i in range(4))
    state.chat_llm = FakeLLM([chat_reply(long_answer)])
    bot = FlakyBot([None, TelegramError("Forbidden")])

    with pytest.raises(TelegramError):
        ask(bot, state)

    (part1,) = bot.message_ids(CHAT)
    assert chat_turns(seed_conn, story_id) == [("user", "Why does it matter?", 501), ("assistant", long_answer, part1)]
    assert pipeline.lookup_story(state.db_path, CHAT, part1).story.id == story_id


def test_chat_send_failure_before_any_part_records_nothing(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = FlakyBot([TelegramError("Forbidden")])

    with pytest.raises(TelegramError):
        ask(bot, state)

    assert chat_turns(seed_conn, story_id) == []


def test_chat_uses_chat_llm_when_set(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.llm = FakeLLM()
    state.chat_llm = FakeLLM([chat_reply("From chat client.")])
    bot = StubBot()

    ask(bot, state)

    assert bot.texts() == [labelled("From chat client.")]
    assert state.llm.call_count == 0


def test_chat_falls_back_to_digest_llm_without_chat_llm(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = None
    state.llm = FakeLLM([chat_reply("From digest client.")])
    bot = StubBot()

    ask(bot, state)

    assert bot.texts() == [labelled("From digest client.")]


def test_chat_question_and_headline_are_the_background_query(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])

    ask(StubBot(), state, "What next?")

    assert no_search == ["Headline 1\nWhat next?"]


# --- handler registration and chat LLM wiring -------------------------------------------------


def text_handler(application):
    (handler,) = [h for h in application.handlers[0] if getattr(h, "callback", None) is app.text_message]
    return handler


def edited_update(bot, text="why?"):
    message = {"message_id": 9, "date": 0, "edit_date": 1, "chat": {"id": CHAT, "type": "private"},
               "from": {"id": CHAT, "is_bot": False, "first_name": "Ann"}, "text": text,
               "reply_to_message": {"message_id": 77, "date": 0, "chat": {"id": CHAT, "type": "private"}}}
    return Update.de_json({"update_id": 3, "edited_message": message}, bot)


def test_text_handler_is_non_blocking_and_matches_new_messages(tmp_path):
    handler = text_handler(build(tmp_path / "x.sqlite", with_jobs=False))

    assert handler.block is False
    assert handler.check_update(make_update(StubBot(), "why?", reply_to=77))


def test_text_handler_ignores_edited_messages(tmp_path):
    handler = text_handler(build(tmp_path / "x.sqlite", with_jobs=False))

    assert not handler.check_update(edited_update(StubBot()))


def test_text_handler_ignores_commands(tmp_path):
    handler = text_handler(build(tmp_path / "x.sqlite", with_jobs=False))

    assert not handler.check_update(make_update(StubBot(), "/digest"))


def test_build_application_chat_llm_factory_defaults_to_the_given_llm_factory(tmp_path):
    state = build(tmp_path / "x.sqlite", with_jobs=False).bot_data[STATE_KEY]

    assert state.chat_llm_factory is never_called
    assert state.chat_llm is None


def test_build_application_default_chat_llm_factory_is_the_chat_gemini_client(tmp_path):
    application = app.build_application(
        TOKEN, allowed_chat_ids=[1], db_path=tmp_path / "x.sqlite", topics=[AI],
        qdrant_factory=never_called, with_jobs=False,
    )

    assert application.bot_data[STATE_KEY].chat_llm_factory is app.chat_gemini_client


def test_build_application_explicit_chat_llm_factory_is_kept(tmp_path):
    chat_factory = lambda: FakeLLM(model="chat")  # noqa: E731

    state = build(tmp_path / "x.sqlite", with_jobs=False, chat_llm_factory=chat_factory).bot_data[STATE_KEY]

    assert state.chat_llm_factory is chat_factory


def test_post_init_creates_the_chat_llm(state):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    state.llm_factory = lambda: FakeLLM(model="digest")
    state.chat_llm_factory = lambda: FakeLLM(model="chat")

    try:
        run(app.post_init(lifecycle_app(state, StubBot())))
        assert state.llm.model == "digest"
        assert state.chat_llm.model == "chat"
    finally:
        spy.real.close()


def test_post_init_without_chat_factory_shares_the_digest_llm(state):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    state.chat_llm_factory = None

    try:
        run(app.post_init(lifecycle_app(state, StubBot())))
        assert state.chat_llm is state.llm
    finally:
        spy.real.close()


# --- /digest progress note and model log -------------------------------------------------


class EditSignalBot(StubBot):
    """Sets ``edited`` when the progress note is edited (the slow build waits for it)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.edited = threading.Event()

    async def edit_message_text(self, text=None, **kwargs):
        self.edited.set()
        return await super().edit_message_text(text, **kwargs)


def slow_build(monkeypatch, bot):
    """Make build_today_digest wait (up to 5 s) until the bot's note was edited."""
    real = pipeline.build_today_digest

    def slow(*args):
        bot.edited.wait(5)
        return real(*args)

    monkeypatch.setattr(app.pipeline, "build_today_digest", slow)


def test_slow_build_edits_the_building_note_once(state, ai_clusters, monkeypatch):
    monkeypatch.setattr(config, "DIGEST_PROGRESS_NOTE_SECONDS", 0.05)
    bot = EditSignalBot()
    slow_build(monkeypatch, bot)

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    ((text, kwargs),) = bot.edits
    assert text == "Gemini is busy right now, still working on the AI & Tech digest…"
    note = bot.messages[0]
    assert kwargs == {"chat_id": CHAT, "message_id": note.message_id}
    assert note.text == "Building today's AI & Tech digest…"
    assert "Top 2 stories" in bot.texts()[1]


def test_fast_build_does_not_edit_the_note(state, ai_clusters):
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    assert bot.edits == []
    assert "Top 2 stories" in bot.texts()[1]


def test_failing_note_edit_does_not_break_delivery(state, ai_clusters, monkeypatch, caplog):
    monkeypatch.setattr(config, "DIGEST_PROGRESS_NOTE_SECONDS", 0.05)
    bot = EditSignalBot(edit_error=TelegramError("message to edit not found"))
    slow_build(monkeypatch, bot)

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, state, args=["ai"])))

    assert len(bot.edits) == 1
    assert len(bot.texts()) == 4  # note, header, 2 stories
    assert "could not edit the progress note" in caplog.text


def test_daily_job_build_has_no_progress_note(state, ai_clusters, monkeypatch):
    monkeypatch.setattr(config, "DIGEST_PROGRESS_NOTE_SECONDS", 0)
    bot = StubBot()

    run(app.deliver_topic(bot, state, AI, [CHAT]))

    assert bot.edits == []


def test_progress_note_does_not_cancel_the_build(monkeypatch):
    monkeypatch.setattr(config, "DIGEST_PROGRESS_NOTE_SECONDS", 0.01)
    bot = StubBot()
    note = SimpleNamespace(chat_id=CHAT, message_id=5)

    async def scenario():
        build = asyncio.ensure_future(asyncio.to_thread(lambda: threading.Event().wait(0.1) or "built"))
        await app.progress_note(bot, note, build, "Science")
        return await build

    assert run(scenario()) == "built"
    assert len(bot.edits) == 1


def test_deliver_topic_logs_the_model_of_a_new_build(state, ai_clusters, caplog):
    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(app.deliver_topic(StubBot(), state, AI, [CHAT]))

    assert "built by model fake-echo" in caplog.text


# --- plain-text follow-ups -----------------------------------------------------------------


def discuss(state, seed_conn, story_id, at, chat_id=CHAT, message_id=1001):
    """Record a delivered exchange about ``story_id`` answered at ``at``."""
    pipeline.record_chat_exchange(
        state.db_path, chat_id=chat_id, story_id=story_id, question="Earlier?", question_message_id=400,
        answer="Earlier answer.", answer_message_ids=[message_id], asked_at=at, answered_at=at,
    )


def test_plain_text_within_window_continues_the_latest_story(state, seed_conn, no_search, clock, caplog):
    story_id = map_story(state, seed_conn)
    discuss(state, seed_conn, story_id, NOW)
    clock.advance(config.CHAT_FOLLOWUP_WINDOW_MINUTES * 60)  # exactly at the edge
    state.chat_llm = FakeLLM([chat_reply("Follow-up answer.")])
    bot = StubBot()

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert bot.texts() == [labelled("Follow-up answer.")]
    assert '<turn role="assistant">Earlier answer.</turn>' in state.chat_llm.calls[0].prompt
    assert bot.sent[0][2]["reply_parameters"].message_id == 501
    assert chat_turns(seed_conn, story_id)[-2:] == [
        ("user", "And then?", 501), ("assistant", "Follow-up answer.", bot.message_ids(CHAT)[0]),
    ]
    assert f"text -> follow-up (story {story_id})" in caplog.text


def test_text_hint_explains_how_to_reply_to_a_story():
    assert "Reply" in app.TEXT_HINT
    assert "/digest" in app.TEXT_HINT and "/help" in app.TEXT_HINT


def test_plain_text_just_outside_the_window_gets_hint(state, seed_conn, no_search, clock):
    story_id = map_story(state, seed_conn)
    discuss(state, seed_conn, story_id, NOW)
    clock.advance(config.CHAT_FOLLOWUP_WINDOW_MINUTES * 60 + 1)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert bot.texts() == [app.TEXT_HINT]
    assert state.chat_llm.call_count == 0


def test_plain_text_follow_up_uses_only_the_latest_discussed_story(state, seed_conn, no_search, clock):
    seed_digest(seed_conn, stories=((("BBC", True),), (("Verge", True),)))
    s1, s2 = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS).stories
    discuss(state, seed_conn, s1.id, NOW, message_id=1001)
    discuss(state, seed_conn, s2.id, NOW + timedelta(minutes=1), message_id=1002)
    clock.advance(120)
    state.chat_llm = FakeLLM([chat_reply()])

    bot = StubBot()

    run(app.text_message(make_update(bot, "More?"), make_context(bot, state)))

    assert "Headline 2" in state.chat_llm.calls[0].prompt
    assert "Headline 1" not in state.chat_llm.calls[0].prompt


def test_plain_text_ignores_other_chats_turns(state, seed_conn, no_search, clock):
    story_id = map_story(state, seed_conn, chat_id=7)
    discuss(state, seed_conn, story_id, NOW, chat_id=7)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert bot.texts() == [app.TEXT_HINT]
    assert state.chat_llm.call_count == 0


def test_reply_to_non_story_message_gets_not_a_story_even_during_a_conversation(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    discuss(state, seed_conn, story_id, NOW)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    run(app.text_message(make_update(bot, "why?", reply_to=12), make_context(bot, state)))

    assert bot.texts() == [app.NOT_A_STORY]
    assert state.chat_llm.call_count == 0


# --- log_text_path: one INFO line per path, never the content -----------------------------

SECRET_QUESTION = "zebra-quokka-7731 what about my bank?"


def path_lines(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == "briefly.bot.app" and r.levelno == logging.INFO and " text -> " in r.getMessage()]


def run_logged(caplog, coro):
    with caplog.at_level(logging.DEBUG):
        run(coro)
    assert SECRET_QUESTION.split()[0] not in caplog.text
    return path_lines(caplog)


def test_log_path_answered(state, seed_conn, no_search, caplog):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, SECRET_QUESTION, reply_to=77), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> answered (story {story_id})"]


def test_log_path_follow_up(state, seed_conn, no_search, clock, caplog):
    story_id = map_story(state, seed_conn)
    discuss(state, seed_conn, story_id, NOW)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, SECRET_QUESTION), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> follow-up (story {story_id})"]


def test_log_path_hint(state, caplog):
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, SECRET_QUESTION), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> hint"]


def test_log_path_not_a_story(state, caplog):
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, SECRET_QUESTION, reply_to=12), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> not-a-story"]


def test_log_path_empty(state, seed_conn, caplog):
    story_id = map_story(state, seed_conn)
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, "   ", reply_to=77), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> empty (story {story_id})"]


def test_log_path_too_long(state, seed_conn, caplog):
    story_id = map_story(state, seed_conn)
    bot = StubBot()
    long_question = SECRET_QUESTION + " " + "x" * config.CHAT_MAX_QUESTION_CHARS

    lines = run_logged(caplog, app.text_message(make_update(bot, long_question, reply_to=77), make_context(bot, state)))

    assert lines == [f"chat {CHAT}: text -> too-long (story {story_id})"]


def test_log_path_answer_failure_logs_no_content(state, seed_conn, no_search, caplog):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([LLMError("down")])
    bot = StubBot()

    lines = run_logged(caplog, app.text_message(make_update(bot, SECRET_QUESTION, reply_to=77), make_context(bot, state)))

    assert len(lines) == 1 and "answered" in lines[0]


# --- chat provenance label / web-search note ----------------------------------------------------


def test_chat_general_answer_is_labelled_but_stored_bare(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("Generally, a benchmark.", source="general")])
    bot = StubBot()

    ask(bot, state, "What is it?")

    (text,) = bot.texts()
    assert text == f"<b>{SOURCE_LABELS['general']}</b>\n\nGenerally, a benchmark."
    assert "ℹ️" in text
    answer_id = bot.message_ids(CHAT)[0]
    assert chat_turns(seed_conn, story_id)[-1] == ("assistant", "Generally, a benchmark.", answer_id)


def test_chat_web_search_answer_shows_the_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("I can't say.", needs_web_search=True, search_query="who is ceo now")])
    bot = StubBot()

    ask(bot, state, "Who runs it now?")

    (text,) = bot.texts()
    assert text.endswith(f"<i>{WEB_SEARCH_NOTE}</i>")
    assert "who is ceo now" not in text


def test_chat_answer_without_web_search_has_no_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply("Done.")])
    bot = StubBot()

    ask(bot, state)

    assert WEB_SEARCH_NOTE not in bot.texts()[0]


# --- web search in the chat (M5 step 4) --------------------------------------------------------

from briefly.bot.format import MIXED_WEB_LABEL, WEB_SEARCH_NOTHING_NOTE  # noqa: E402
from briefly.web import search as web_search_module  # noqa: E402
from briefly.web.search import DailyCap, WebResult  # noqa: E402

WEB_R1 = WebResult(url="https://www.one.example/a", title="One", content="First snippet.")
WEB_R2 = WebResult(url="https://two.example/b", title="Two", content="Second snippet.")


def web_answer(answer="Per one.example, it launched.", cited=(), *, source="web", web_cited=()):
    return ChatAnswer(
        answer=answer, cited_ids=list(cited), used_background=False, source=source,
        needs_web_search=False, search_query="", web_cited=list(web_cited),
    )


class RecordingSearch:
    def __init__(self, results=(WEB_R1, WEB_R2)):
        self.results = list(results)
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        return self.results


def test_chat_web_answer_sends_web_label_and_links(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.chat_llm = FakeLLM([
        chat_reply("Not in the articles.", needs_web_search=True, search_query="launch date"),
        web_answer(web_cited=[1]),
    ])
    bot = StubBot()

    ask(bot, state, "When did it launch?")

    (text,) = bot.texts()
    assert state.web_search.queries == ["launch date"]
    assert text == (
        f"<b>{SOURCE_LABELS['web']}</b>\n\nPer one.example, it launched.\n\n"
        '<i>Web:</i> <a href="https://www.one.example/a">one.example</a>'
    )
    assert WEB_SEARCH_NOTE not in text


def test_chat_web_answer_with_articles_gets_mixed_web_label(state, seed_conn, no_search):
    map_story(state, seed_conn)
    story = pipeline.lookup_story(state.db_path, CHAT, 77).story
    state.web_search = RecordingSearch()
    state.chat_llm = FakeLLM([
        chat_reply("First.", needs_web_search=True),
        web_answer("Both.", cited=[story.article_ids[0]], source="mixed", web_cited=[2]),
    ])
    bot = StubBot()

    ask(bot, state)

    (text,) = bot.texts()
    assert text.startswith(f"<b>{MIXED_WEB_LABEL}</b>")
    assert "<i>Sources:</i>" in text
    assert '<i>Web:</i> <a href="https://two.example/b">two.example</a>' in text


def test_chat_web_answer_stores_the_bare_answer(state, seed_conn, no_search):
    story_id = map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.chat_llm = FakeLLM([chat_reply("First.", needs_web_search=True), web_answer("Bare web answer.", web_cited=[1])])
    bot = StubBot()

    ask(bot, state, "Q?")

    answer_id = bot.message_ids(CHAT)[0]
    assert chat_turns(seed_conn, story_id) == [("user", "Q?", 501), ("assistant", "Bare web answer.", answer_id)]


def test_chat_web_found_nothing_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.chat_llm = FakeLLM([chat_reply("First.", needs_web_search=True),
                              web_answer("Nothing useful online.", source="general")])
    bot = StubBot()

    ask(bot, state)

    (text,) = bot.texts()
    assert text.endswith(f"<i>{WEB_SEARCH_NOTHING_NOTE}</i>")
    assert WEB_SEARCH_NOTE not in text
    assert "Web:" not in text


def test_chat_web_capped_shows_unavailable_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.web_cap = DailyCap(0)
    state.chat_llm = FakeLLM([chat_reply("First.", needs_web_search=True)])
    bot = StubBot()

    ask(bot, state)

    assert state.web_search.queries == []
    assert bot.texts()[0].endswith(f"<i>{WEB_SEARCH_NOTE}</i>")


def test_chat_asked_search_capped_shows_the_note(state, seed_conn, no_search):
    """The user asked for a search the model didn't flag; with the cap reached the note still shows."""
    map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.web_cap = DailyCap(0)
    state.chat_llm = FakeLLM([chat_reply("The articles say it was paused.")])
    bot = StubBot()

    ask(bot, state, "Check what happened next")

    assert state.web_search.queries == []
    (text,) = bot.texts()
    assert text.endswith(f"<i>{WEB_SEARCH_NOTE}</i>")


def test_chat_asked_search_disabled_has_no_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = None
    state.chat_llm = FakeLLM([chat_reply("The articles say it was paused.")])
    bot = StubBot()

    ask(bot, state, "Check what happened next")

    assert WEB_SEARCH_NOTE not in bot.texts()[0]


def test_chat_uses_the_shared_web_cap(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = RecordingSearch()
    state.chat_llm = FakeLLM([chat_reply("First.", needs_web_search=True), web_answer(web_cited=[1])])

    ask(StubBot(), state)

    assert state.web_cap.used(NOW) == 1


def test_chat_general_answer_with_search_disabled_has_no_note(state, seed_conn, no_search):
    map_story(state, seed_conn)
    state.web_search = None
    state.chat_llm = FakeLLM([chat_reply("Generally, X.", source="general")])
    bot = StubBot()

    ask(bot, state)

    assert bot.texts() == [f"<b>{SOURCE_LABELS['general']}</b>\n\nGenerally, X."]


def test_bot_state_default_web_search_is_off_with_a_config_cap(state):
    assert state.web_search is None
    assert state.web_search_factory is None
    assert state.web_cap.limit == config.WEB_SEARCH_MAX_PER_DAY


def test_build_application_with_fake_llm_has_no_web_search_factory(tmp_path):
    state = build(tmp_path / "x.sqlite", with_jobs=False).bot_data[STATE_KEY]

    assert state.web_search_factory is None
    assert state.web_search is None


def test_build_application_with_real_llm_defaults_to_tavily_search(tmp_path):
    application = app.build_application(
        TOKEN, allowed_chat_ids=[1], db_path=tmp_path / "x.sqlite", topics=[AI],
        qdrant_factory=never_called, with_jobs=False,
    )

    assert application.bot_data[STATE_KEY].web_search_factory is web_search_module.tavily_search


def test_build_application_explicit_web_search_factory_is_kept_and_not_called(tmp_path):
    state = build(tmp_path / "x.sqlite", with_jobs=False, web_search_factory=never_called).bot_data[STATE_KEY]

    assert state.web_search_factory is never_called
    assert state.web_search is None


def test_post_init_creates_the_web_search_from_the_factory(state):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    searcher = RecordingSearch()
    state.web_search_factory = lambda: searcher

    try:
        run(app.post_init(lifecycle_app(state, StubBot())))
        assert state.web_search is searcher
    finally:
        spy.real.close()


@pytest.mark.parametrize("factory", [None, lambda: None])
def test_post_init_without_web_search_logs_disabled(state, caplog, factory):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    state.web_search_factory = factory

    try:
        with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
            run(app.post_init(lifecycle_app(state, StubBot())))
        assert state.web_search is None
        assert "web search is disabled" in caplog.text
    finally:
        spy.real.close()


# --- RedactingFormatter: extra secrets ------------------------------------------------------

TAVILY = "tvly-FAKEKEY-for-tests-0123"


def test_redacting_formatter_masks_tavily_key_by_default(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", TAVILY)
    formatter = app.RedactingFormatter("%(message)s", TOKEN)

    text = format_record(formatter, f"Authorization: Bearer {TAVILY}; bot{TOKEN}")

    assert TAVILY not in text and TOKEN not in text
    assert "Bearer <SECRET>" in text and "bot<TOKEN>" in text


def test_redacting_formatter_without_tavily_key_leaves_text_alone(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", None)
    formatter = app.RedactingFormatter("%(message)s", None)

    assert format_record(formatter, "plain text") == "plain text"


def test_redacting_formatter_explicit_extra_secrets_skip_empty_and_none(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", TAVILY)
    formatter = app.RedactingFormatter("%(message)s", None, extra_secrets=[None, "", "s3cret"])

    text = format_record(formatter, f"a s3cret b {TAVILY}")

    assert text == f"a <SECRET> b {TAVILY}"  # explicit list replaces the default


def test_redacting_formatter_empty_extra_secrets_masks_nothing(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", TAVILY)
    formatter = app.RedactingFormatter("%(message)s", None, extra_secrets=[])

    assert format_record(formatter, f"k={TAVILY}") == f"k={TAVILY}"


def test_redacting_formatter_masks_extra_secret_in_traceback(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", TAVILY)
    formatter = app.RedactingFormatter("%(message)s", None)
    try:
        raise RuntimeError(f"key {TAVILY}")
    except RuntimeError:
        import sys

        text = format_record(formatter, "failed", sys.exc_info())

    assert "RuntimeError" in text and TAVILY not in text


# --- chat queue: per-chat FIFO, limit, typing, deferred follow-ups -----------------------------


def question_of(prompt):
    return prompt.rsplit("<question>", 1)[1].split("</question>", 1)[0]


class HeldLLM:
    """A chat responder answering "Re: <question>"; questions in ``hold`` block until ``release``.

    ``fail`` maps a question to an exception raised (after the hold) instead of answering.
    """

    def __init__(self, hold=(), fail=None):
        self.hold = set(hold)
        self.fail = fail or {}
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, prompt, schema, system):
        question = question_of(prompt)
        if question in self.hold:
            self.started.set()
            self.release.wait(5)
        if question in self.fail:
            return self.fail[question]
        return chat_reply(f"Re: {question}")


def exchange(question):
    """How an answered ``question`` appears in the next prompt's history."""
    return f'<turn role="user">{question}</turn>\n<turn role="assistant">Re: {question}</turn>'


async def wait_until(predicate, timeout=5.0):
    for _ in range(int(timeout / 0.005)):
        if predicate():
            return
        await REAL_SLEEP(0.005)
    raise AssertionError("condition not reached in time")


def send(bot, state, text, update_id, *, reply_to=77, chat_id=CHAT):
    """Start ``text_message`` for one message as a task (call it inside a running loop)."""
    update = make_update(bot, text, reply_to=reply_to, update_id=update_id, chat_id=chat_id)
    return asyncio.create_task(app.text_message(update, make_context(bot, state)))


async def queue_up(bot, state, held, texts, *, first_reply_to=77, reply_to=77):
    """Send ``texts[0]`` (held in the LLM), then queue each following text, one by one in order."""
    tasks = [send(bot, state, texts[0], 1, reply_to=first_reply_to)]
    await asyncio.to_thread(held.started.wait, 5)
    for k, text in enumerate(texts[1:], start=1):
        tasks.append(send(bot, state, text, k + 1, reply_to=reply_to))
        await wait_until(lambda k=k: state.chat_waiting.get(CHAT, 0) == k)
    return tasks


async def other_tasks_after_settling():
    """Tasks still pending besides the current one, after letting cancellations run."""
    for _ in range(5):
        await REAL_SLEEP(0)
    return [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]


def queue_is_clean(state, chat_id=CHAT):
    lock = state.chat_locks.get(chat_id)
    return state.chat_waiting == {} and (lock is None or not lock.locked())


@pytest.fixture
def typing_starts(monkeypatch):
    """Chat ids for which ``keep_typing`` was started (the real one still runs)."""
    started = []
    real = app.keep_typing

    def spy(bot, chat_id):
        started.append(chat_id)
        return real(bot, chat_id)

    monkeypatch.setattr(app, "keep_typing", spy)
    return started


def quoted_id(bot, text):
    """The message id ``text`` was sent as a reply to (None if not quoted)."""
    params = next(kwargs.get("reply_parameters") for _, t, kwargs in bot.sent if t == text)
    return None if params is None else params.message_id


def test_chat_queued_questions_are_answered_in_order_with_history(state, seed_conn, no_search):
    map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()
    questions = ["One?", "Two?", "Three?", "Four?"]

    async def scenario():
        tasks = await queue_up(bot, state, held, questions)
        calls_while_held = state.chat_llm.call_count
        held.release.set()
        await asyncio.gather(*tasks)
        return calls_while_held

    assert run(scenario()) == 1
    assert bot.texts() == [labelled(f"Re: {q}") for q in questions]
    assert [kwargs["reply_parameters"].message_id for _, _, kwargs in bot.sent] == [501, 502, 503, 504]
    assert [question_of(c.prompt) for c in state.chat_llm.calls] == questions
    for previous, call in zip(questions, state.chat_llm.calls[1:]):
        assert exchange(previous) in call.prompt
    assert app.QUEUE_FULL not in bot.texts()
    assert not any("Easy" in t for t in bot.texts())
    assert queue_is_clean(state)


def test_chat_question_beyond_the_queue_limit_gets_queue_full(state, seed_conn, no_search, caplog):
    story_id = map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "Two?", "Three?", "Four?"])
        with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
            await app.text_message(make_update(bot, "Five?", reply_to=77, update_id=5), make_context(bot, state))
        texts_when_full = bot.texts()
        held.release.set()
        await asyncio.gather(*tasks)
        return texts_when_full

    assert run(scenario()) == [app.QUEUE_FULL]
    assert quoted_id(bot, app.QUEUE_FULL) == 505
    assert state.chat_llm.call_count == 4
    assert all("Five?" not in c.prompt for c in state.chat_llm.calls)
    assert path_lines(caplog) == [f"chat {CHAT}: text -> queue-full (story {story_id})"]
    assert queue_is_clean(state)


def test_chat_queue_limit_is_per_chat(state, seed_conn, no_search):
    state.allowed_chat_ids = frozenset({CHAT, 43})
    map_story(state, seed_conn)
    map_story(state, seed_conn, chat_id=43)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "Two?", "Three?", "Four?"])
        await app.text_message(make_update(bot, "Other?", chat_id=43, reply_to=77, update_id=9),
                               make_context(bot, state))
        texts_43 = bot.texts(43)
        held.release.set()
        await asyncio.gather(*tasks)
        return texts_43

    assert run(scenario()) == [labelled("Re: Other?")]
    assert app.QUEUE_FULL not in bot.texts()


def test_chat_full_queue_refuses_without_llm_typing_or_counting(state, seed_conn, no_search, typing_starts):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM()
    state.chat_waiting[CHAT] = config.CHAT_MAX_QUEUED_PER_CHAT
    bot = StubBot()

    ask(bot, state)

    assert bot.texts() == [app.QUEUE_FULL]
    assert quoted_id(bot, app.QUEUE_FULL) == 501
    assert state.chat_llm.call_count == 0
    assert typing_starts == [] and bot.actions == []
    assert state.chat_waiting == {CHAT: config.CHAT_MAX_QUEUED_PER_CHAT}


def test_chat_one_below_the_queue_limit_still_queues(state, seed_conn, no_search, monkeypatch):
    """The limit counts waiting questions only, not the one being answered."""
    monkeypatch.setattr(config, "CHAT_MAX_QUEUED_PER_CHAT", 1)
    map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "Two?"])
        await app.text_message(make_update(bot, "Three?", reply_to=77, update_id=3), make_context(bot, state))
        held.release.set()
        await asyncio.gather(*tasks)

    run(scenario())

    assert bot.texts() == [app.QUEUE_FULL, labelled("Re: One?"), labelled("Re: Two?")]


# --- chat queue: cleanup of the counter, the lock and typing on every path ----------------------


def test_chat_success_leaves_the_queue_clean(state, seed_conn, no_search, typing_starts):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = StubBot()

    async def scenario():
        await app.text_message(make_update(bot, "Why?", reply_to=77), make_context(bot, state))
        return await other_tasks_after_settling()

    assert run(scenario()) == []
    assert typing_starts == [CHAT]
    assert queue_is_clean(state)


def test_chat_llm_error_is_quoted_and_the_next_question_still_runs(state, seed_conn, no_search, typing_starts):
    story_id = map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"}, fail={"One?": LLMError("down")})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "Two?"])
        held.release.set()
        await asyncio.gather(*tasks)
        return await other_tasks_after_settling()

    assert run(scenario()) == []
    assert bot.texts() == [app.CHAT_UNAVAILABLE, labelled("Re: Two?")]
    assert quoted_id(bot, app.CHAT_UNAVAILABLE) == 501
    assert "One?" not in state.chat_llm.calls[1].prompt  # the failed exchange isn't history
    assert [t[1] for t in chat_turns(seed_conn, story_id)] == ["Two?", "Re: Two?"]
    assert typing_starts == [CHAT, CHAT]
    assert queue_is_clean(state)


def test_chat_pipeline_crash_leaves_the_queue_clean(state, seed_conn, no_search, monkeypatch, typing_starts):
    map_story(state, seed_conn)

    def crash(*args, **kwargs):
        raise RuntimeError("qdrant exploded")

    monkeypatch.setattr(app.pipeline, "answer_story_question", crash)
    bot = StubBot()

    async def scenario():
        with pytest.raises(RuntimeError):
            await app.text_message(make_update(bot, "Why?", reply_to=77), make_context(bot, state))
        return await other_tasks_after_settling()

    assert run(scenario()) == []
    assert typing_starts == [CHAT]
    assert queue_is_clean(state)


def test_chat_send_failure_leaves_the_queue_clean(state, seed_conn, no_search, typing_starts):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])
    bot = FlakyBot([TelegramError("Forbidden")])

    async def scenario():
        with pytest.raises(TelegramError):
            await app.text_message(make_update(bot, "Why?", reply_to=77), make_context(bot, state))
        return await other_tasks_after_settling()

    assert run(scenario()) == []
    assert typing_starts == [CHAT]
    assert queue_is_clean(state)


def test_chat_question_cancelled_while_waiting_leaves_the_queue_clean(state, seed_conn, no_search, typing_starts):
    map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        first, second = await queue_up(bot, state, held, ["One?", "Two?"])
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        waiting_after_cancel = dict(state.chat_waiting)
        held.release.set()
        await first
        return waiting_after_cancel, await other_tasks_after_settling()

    waiting_after_cancel, pending = run(scenario())

    assert waiting_after_cancel == {}
    assert pending == []
    assert bot.texts() == [labelled("Re: One?")]
    assert state.chat_llm.call_count == 1
    assert queue_is_clean(state)


def test_chat_queued_question_shows_typing_while_waiting(state, seed_conn, no_search, typing_starts):
    map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "Two?"])
        started_while_waiting = list(typing_starts)
        held.release.set()
        await asyncio.gather(*tasks)
        return started_while_waiting, await other_tasks_after_settling()

    started_while_waiting, pending = run(scenario())

    assert started_while_waiting == [CHAT, CHAT]
    assert pending == []


@pytest.mark.parametrize("text", ["   ", "x" * (config.CHAT_MAX_QUESTION_CHARS + 1)])
def test_chat_refused_question_starts_no_typing(state, seed_conn, no_search, typing_starts, text):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM()
    bot = StubBot()

    ask(bot, state, text)

    assert typing_starts == [] and bot.actions == []
    assert queue_is_clean(state)


# --- chat queue: logs ---------------------------------------------------------------------------


def test_chat_queue_logs_how_many_are_ahead_and_never_the_questions(state, seed_conn, no_search, caplog):
    story_id = map_story(state, seed_conn)
    secrets = ["okapi-1 one?", "okapi-2 two?", "okapi-3 three?", "okapi-4 four?", "okapi-5 five?"]
    held = HeldLLM(hold={secrets[0]})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, secrets[:4])
        await app.text_message(make_update(bot, secrets[4], reply_to=77, update_id=5), make_context(bot, state))
        held.release.set()
        await asyncio.gather(*tasks)

    with caplog.at_level(logging.DEBUG):
        run(scenario())

    queued = [r.getMessage() for r in caplog.records if "queued" in r.getMessage()]
    assert queued == [f"chat {CHAT}: text -> queued (story {story_id}, {k} ahead)" for k in (1, 2, 3)]
    assert all(r.levelno == logging.INFO for r in caplog.records if "queued" in r.getMessage())
    assert not any(s.split()[0] in caplog.text for s in secrets)


def test_chat_question_with_nothing_ahead_logs_no_queued_line(state, seed_conn, no_search, caplog):
    map_story(state, seed_conn)
    state.chat_llm = FakeLLM([chat_reply()])

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        ask(StubBot(), state)

    assert "queued" not in caplog.text


# --- chat queue: plain follow-ups resolved when their turn comes --------------------------------


def two_story_digest(state, seed_conn):
    """Today's digest with stories A ("Headline 1", mapped to message 77) and B ("Headline 2")."""
    seed_digest(seed_conn, stories=((("BBC", True),), (("Verge", True),)))
    a, b = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS).stories
    pipeline.record_story_messages(state.db_path, [(CHAT, 77, a.id)], NOW)
    return a.id, b.id


def test_plain_follow_up_while_busy_continues_the_story_in_flight(state, seed_conn, no_search, caplog):
    a_id, b_id = two_story_digest(state, seed_conn)
    discuss(state, seed_conn, b_id, NOW - timedelta(minutes=5))  # B was the latest before A's question
    held = HeldLLM(hold={"About A?"})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["About A?", "And then?"], reply_to=None)
        held.release.set()
        await asyncio.gather(*tasks)

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(scenario())

    follow_up_prompt = state.chat_llm.calls[1].prompt
    assert "Headline 1" in follow_up_prompt and "Headline 2" not in follow_up_prompt
    assert exchange("About A?") in follow_up_prompt
    assert bot.texts() == [labelled("Re: About A?"), labelled("Re: And then?")]
    assert bot.sent[1][2]["reply_parameters"].message_id == 502
    assert [t[1] for t in chat_turns(seed_conn, a_id)][-2:] == ["And then?", "Re: And then?"]
    assert f"chat {CHAT}: text -> queued (story resolved when its turn comes, 1 ahead)" in caplog.text
    assert f"chat {CHAT}: text -> follow-up (story {a_id})" in path_lines(caplog)
    assert queue_is_clean(state)


def test_plain_follow_up_while_busy_gets_hint_if_nothing_to_continue(state, seed_conn, no_search, caplog, typing_starts):
    story_id = map_story(state, seed_conn)
    held = HeldLLM(hold={"One?"}, fail={"One?": LLMError("down")})
    state.chat_llm = FakeLLM(held)
    bot = StubBot()

    async def scenario():
        tasks = await queue_up(bot, state, held, ["One?", "And then?"], reply_to=None)
        held.release.set()
        await asyncio.gather(*tasks)
        return await other_tasks_after_settling()

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        pending = run(scenario())

    assert bot.texts() == [app.CHAT_UNAVAILABLE, app.TEXT_HINT]
    assert state.chat_llm.call_count == 1
    assert chat_turns(seed_conn, story_id) == []
    assert path_lines(caplog)[-1] == f"chat {CHAT}: text -> hint"
    assert pending == []
    assert queue_is_clean(state)


def test_plain_text_in_idle_chat_without_story_gets_hint_at_once(state, typing_starts):
    state.chat_llm = FakeLLM()
    bot = StubBot()

    run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert bot.texts() == [app.TEXT_HINT]
    assert typing_starts == [] and bot.actions == []
    assert state.chat_llm.call_count == 0
    assert state.chat_locks == {} and state.chat_waiting == {}


def test_plain_text_in_idle_chat_is_resolved_on_arrival(state, seed_conn, no_search, monkeypatch):
    """Idle chat: the story is looked up before answer_reply, which gets it (no resolver)."""
    story_id = map_story(state, seed_conn)
    discuss(state, seed_conn, story_id, NOW)
    seen = []

    async def fake_answer_reply(update, context, sent, *, path="answered", resolve=None):
        seen.append((sent.story.id if sent else None, path, resolve))

    monkeypatch.setattr(app, "answer_reply", fake_answer_reply)
    bot = StubBot()

    run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert seen == [(story_id, "follow-up", None)]


def test_plain_text_in_busy_chat_defers_the_lookup(state, monkeypatch):
    lookups, seen = [], []
    monkeypatch.setattr(app.pipeline, "lookup_followup_story", lambda *a: lookups.append(a))

    async def fake_answer_reply(update, context, sent, *, path="answered", resolve=None):
        seen.append((sent, path, resolve is not None))

    monkeypatch.setattr(app, "answer_reply", fake_answer_reply)
    state.chat_waiting[CHAT] = 1
    bot = StubBot()

    run(app.text_message(make_update(bot, "And then?"), make_context(bot, state)))

    assert seen == [(None, "follow-up", True)]
    assert lookups == []


# --- _queue_busy and answer_reply's arguments ---------------------------------------------------


def test_queue_busy_false_for_an_unknown_chat(state):
    assert app._queue_busy(state, CHAT) is False


def test_queue_busy_false_with_a_free_lock_and_nobody_waiting(state):
    state.chat_locks[CHAT] = asyncio.Lock()

    assert app._queue_busy(state, CHAT) is False


def test_queue_busy_true_when_someone_waits_even_if_the_lock_is_free(state):
    state.chat_locks[CHAT] = asyncio.Lock()
    state.chat_waiting[CHAT] = 1

    assert app._queue_busy(state, CHAT) is True


def test_queue_busy_true_while_the_lock_is_held(state):
    async def check():
        lock = state.chat_locks.setdefault(CHAT, asyncio.Lock())
        async with lock:
            return app._queue_busy(state, CHAT), app._queue_busy(state, 43)

    assert run(check()) == (True, False)


def test_answer_reply_needs_a_story_or_a_resolver(state):
    bot = StubBot()

    with pytest.raises(ValueError):
        run(app.answer_reply(make_update(bot, "Why?"), make_context(bot, state), None))
    assert bot.sent == []


# --- users and open access (M6 step 1) ----------------------------------------------------------

ADMIN = 7
NEWCOMER = 99


@pytest.fixture
def open_state(state):
    """The shared state in open mode: anyone may register, up to 3 users; chat 7 is an admin."""
    state.access_mode = "open"
    state.allowed_chat_ids = frozenset()
    state.admin_chat_ids = frozenset({ADMIN})
    state.max_users = 3
    return state


@pytest.fixture
def touches(monkeypatch):
    """Chat ids passed to ``pipeline.touch_user`` by the gate (the real function still runs)."""
    calls = []
    real = pipeline.touch_user

    def spy(db_path, chat_id, *args, **kwargs):
        calls.append(chat_id)
        return real(db_path, chat_id, *args, **kwargs)

    monkeypatch.setattr(app.pipeline, "touch_user", spy)
    return calls


@pytest.fixture
def broken_db(monkeypatch):
    """``touch_user`` fails as if the database were locked."""
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "touch_user", fail)


def passes(state, update, bot):
    """True if the gate lets ``update`` through, False if it stops it."""
    try:
        run(app.access_gate(update, make_context(bot, state)))
    except ApplicationHandlerStop:
        return False
    return True


def user_of(state, chat_id):
    return pipeline.get_user(state.db_path, chat_id)


def buttons(markup):
    return [(b.text, b.callback_data) for row in markup.inline_keyboard for b in row]


def ticked(markup):
    """Topic keys whose button is ticked."""
    return [b.callback_data[2:] for row in markup.inline_keyboard for b in row if b.text.startswith("✅")]


def make_user(chat_id, topics=None):
    return db.User(chat_id=chat_id, created_at=NOW, last_seen_at=NOW, topics=topics, active=True, is_admin=False)


# access_gate, open mode


def test_open_gate_registers_a_new_private_chat(open_state):
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert user_of(open_state, NEWCOMER) is not None
    assert open_state.seen[NEWCOMER] == NOW
    assert bot.sent == []


def test_open_gate_new_chat_via_a_button_is_registered(open_state):
    bot = StubBot()

    assert passes(open_state, make_callback(bot, "t:ai", chat_id=NEWCOMER), bot)

    assert user_of(open_state, NEWCOMER) is not None


def test_open_gate_full_sends_bot_full_once_then_stops_silently_without_db(open_state, touches):
    register_users(open_state, 1, 2, 3)
    touches.clear()
    bot = StubBot()

    assert not passes(open_state, make_update(bot, "/start", chat_id=NEWCOMER), bot)
    assert not passes(open_state, make_update(bot, "/start", chat_id=NEWCOMER, update_id=2), bot)

    assert bot.texts() == [app.BOT_FULL]
    assert bot.sent[0][0] == NEWCOMER
    assert touches == [NEWCOMER]  # the second message never reached the database
    assert NEWCOMER in open_state.turned_away
    assert user_of(open_state, NEWCOMER) is None


def test_open_gate_admin_passes_when_full(open_state):
    register_users(open_state, 1, 2, 3)
    bot = StubBot()

    assert passes(open_state, make_update(bot, "/start", chat_id=ADMIN), bot)

    assert user_of(open_state, ADMIN).is_admin is True
    assert bot.sent == []


def test_open_gate_existing_user_passes_when_full(open_state):
    register_users(open_state, 1, 2, 3)  # not in seen: the gate checks the database
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=2), bot)


def test_open_gate_full_callback_gets_an_alert_once(open_state):
    register_users(open_state, 1, 2, 3)
    bot = StubBot()

    assert not passes(open_state, make_callback(bot, "t:ai", chat_id=NEWCOMER), bot)
    assert not passes(open_state, make_callback(bot, "t:ai", chat_id=NEWCOMER, update_id=2), bot)

    # the alert once; a repeat tap is answered silently (no spinning button)
    assert bot.answers == [("cb1", app.BOT_FULL, True), ("cb2", None, False)]
    assert bot.sent == []


@pytest.mark.parametrize("chat_type", ["group", "supergroup", "channel"])
def test_open_gate_drops_group_and_channel_messages_silently(open_state, touches, chat_type):
    bot = StubBot()

    assert not passes(open_state, make_update(bot, "/start", chat_id=-100, chat_type=chat_type), bot)

    assert bot.sent == []
    assert touches == []


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
def test_open_gate_drops_group_callbacks_silently(open_state, touches, chat_type):
    bot = StubBot()

    assert not passes(open_state, make_callback(bot, "t:ai", chat_id=-100, chat_type=chat_type), bot)

    assert bot.answers == [("cb1", None, False)] and bot.sent == []  # answered silently, nothing else
    assert touches == []


@pytest.mark.parametrize("minutes_ago", [0, 1, config.USER_SEEN_UPDATE_MINUTES - 1])
def test_open_gate_recently_seen_chat_skips_the_database(open_state, touches, minutes_ago):
    open_state.seen[5] = NOW - timedelta(minutes=minutes_ago)
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=5), bot)

    assert touches == []
    assert user_of(open_state, 5) is None  # cache only: nothing written


@pytest.mark.parametrize("minutes_ago", [config.USER_SEEN_UPDATE_MINUTES, 60 * 24])
def test_open_gate_writes_last_seen_once_the_cache_entry_is_old(open_state, touches, minutes_ago):
    register_users(open_state, 5)
    touches.clear()
    open_state.seen[5] = NOW - timedelta(minutes=minutes_ago)
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=5), bot)

    assert touches == [5]
    assert open_state.seen[5] == NOW


def test_open_gate_cached_chat_passes_the_cap(open_state):
    """A cached chat is trusted: its database write has no cap, even if the table filled up."""
    register_users(open_state, 1, 2, 3)
    open_state.seen[5] = NOW - timedelta(hours=1)
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=5), bot)


def test_open_gate_db_error_lets_an_admin_through(open_state, broken_db, caplog):
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        assert passes(open_state, make_update(bot, "hello", chat_id=ADMIN), bot)
    assert "could not record the user" in caplog.text


def test_open_gate_db_error_lets_a_cached_chat_through(open_state, broken_db):
    open_state.seen[5] = NOW - timedelta(hours=1)
    bot = StubBot()

    assert passes(open_state, make_update(bot, "hello", chat_id=5), bot)


def test_allowlist_gate_db_error_lets_an_allowed_chat_through(state, broken_db):
    bot = StubBot()

    assert passes(state, make_update(bot, "hello", chat_id=CHAT), bot)


def test_open_gate_db_error_stops_a_new_chat_silently(open_state, broken_db):
    bot = StubBot()

    assert not passes(open_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert bot.sent == []
    assert NEWCOMER not in open_state.seen


def test_gate_turns_an_unexpected_error_into_a_stop(state, caplog):
    bot = StubBot(fail_for={NEWCOMER: RuntimeError("boom")})  # not a TelegramError: _refuse_unlisted lets it out

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"), pytest.raises(ApplicationHandlerStop):
        run(app.access_gate(make_update(bot, "/start", chat_id=NEWCOMER), make_context(bot, state)))
    assert "access gate failed" in caplog.text


def gated_application(state):
    """A real Application with the gate in group -1 and a spy in group 0; returns (application, ran)."""
    application = Application.builder().token(TOKEN).build()
    application.bot_data[STATE_KEY] = state
    ran = []

    async def spy(update, context):
        ran.append(update.update_id)

    application.add_handler(TypeHandler(Update, app.access_gate), group=-1)
    application.add_handler(TypeHandler(Update, spy), group=0)
    # process_update refuses an uninitialized application, and initialize() would call Telegram
    application._initialized = True
    return application, ran


def test_gate_error_never_reaches_group_0(state):
    application, ran = gated_application(state)
    bot = StubBot(fail_for={NEWCOMER: RuntimeError("boom")})

    run(application.process_update(make_update(bot, "/start", chat_id=NEWCOMER)))

    assert ran == []


def test_gated_application_lets_an_allowed_chat_reach_group_0(state):
    """Control for the test above: the same wiring does run group 0 for a chat that passes."""
    application, ran = gated_application(state)

    run(application.process_update(make_update(StubBot(), "/start", chat_id=CHAT, update_id=3)))

    assert ran == [3]


def test_open_gate_non_update_object_is_stopped(open_state, touches):
    with pytest.raises(ApplicationHandlerStop):
        run(app.access_gate("not an update", make_context(StubBot(), open_state)))
    assert touches == []


# access_gate, allowlist mode


def test_allowlist_gate_registers_allowed_chats_as_users(state):
    bot = StubBot()

    assert passes(state, make_update(bot, "hello", chat_id=CHAT), bot)

    assert user_of(state, CHAT) is not None
    assert user_of(state, CHAT).is_admin is False


def test_allowlist_gate_admin_passes_and_is_flagged(state):
    state.admin_chat_ids = frozenset({ADMIN})
    bot = StubBot()

    assert passes(state, make_update(bot, "hello", chat_id=ADMIN), bot)

    assert user_of(state, ADMIN).is_admin is True


def test_allowlist_gate_ignores_the_user_cap(state):
    state.max_users = 0
    bot = StubBot()

    assert passes(state, make_update(bot, "hello", chat_id=CHAT), bot)


def test_allowlist_gate_does_not_register_unlisted_chats(state, touches):
    bot = StubBot()

    assert not passes(state, make_update(bot, "/start", chat_id=NEWCOMER), bot)

    assert touches == []
    assert user_of(state, NEWCOMER) is None
    assert bot.texts() == [f"This is a private bot. Your chat id is {NEWCOMER}."]


# /start and /topics


def test_start_sends_the_welcome_then_the_picker(open_state):
    bot = StubBot()

    run(app.start_command(make_update(bot, "/start"), make_context(bot, open_state)))

    (welcome, welcome_kwargs), (picker, picker_kwargs) = [(t, kw) for _, t, kw in bot.sent]
    assert welcome == app.welcome_text()
    assert welcome_kwargs["parse_mode"] == ParseMode.HTML
    assert picker == app.PICKER_TEXT
    assert buttons(picker_kwargs["reply_markup"]) == [
        ("✅ AI & Tech", "t:ai"), ("✅ Science", "t:science"), ("Done", "t:done"),
    ]


def test_start_picker_ticks_the_configured_defaults(open_state):
    open_state.default_topics = ("science",)
    bot = StubBot()

    run(app.start_command(make_update(bot, "/start"), make_context(bot, open_state)))

    assert buttons(bot.sent[1][2]["reply_markup"])[:2] == [("▫️ AI & Tech", "t:ai"), ("✅ Science", "t:science")]


def test_start_returning_user_sees_their_ticks(open_state):
    pipeline.save_user_topics(open_state.db_path, CHAT, ["science"], NOW)
    bot = StubBot()

    run(app.start_command(make_update(bot, "/start"), make_context(bot, open_state)))

    assert ticked(bot.sent[1][2]["reply_markup"]) == ["science"]


def test_topics_command_shows_the_users_choice(open_state):
    pipeline.save_user_topics(open_state.db_path, CHAT, ["ai"], NOW)
    bot = StubBot()

    run(app.topics_command(make_update(bot, "/topics"), make_context(bot, open_state)))

    ((_, text, kwargs),) = bot.sent
    assert text == app.PICKER_TEXT
    assert ticked(kwargs["reply_markup"]) == ["ai"]


# topic_callback


def tap(state, bot, data, **kwargs):
    return run(app.topic_callback(make_callback(bot, data, **kwargs), make_context(bot, state)))


def saved_topics(state, chat_id=CHAT):
    return user_of(state, chat_id).topics


def test_topic_toggle_off_saves_and_edits_the_keyboard(open_state):
    register_users(open_state, CHAT)
    bot = StubBot()

    tap(open_state, bot, "t:ai")

    assert saved_topics(open_state) == ("science",)
    assert bot.answers == [("cb1", None, False)]
    ((chat_id, message_id, markup),) = bot.markups
    assert (chat_id, message_id) == (CHAT, 900)
    assert buttons(markup) == [("▫️ AI & Tech", "t:ai"), ("✅ Science", "t:science"), ("Done", "t:done")]


def test_topic_toggle_on_saves_in_catalog_order(open_state):
    pipeline.save_user_topics(open_state.db_path, CHAT, ["science"], NOW)
    bot = StubBot()

    tap(open_state, bot, "t:ai")

    assert saved_topics(open_state) == ("ai", "science")
    assert ticked(bot.markups[0][2]) == ["ai", "science"]


def test_topic_toggles_accumulate(open_state):
    register_users(open_state, CHAT)
    bot = StubBot()

    tap(open_state, bot, "t:ai")
    tap(open_state, bot, "t:ai")

    assert saved_topics(open_state) == ("ai", "science")


def test_topic_toggle_creates_a_missing_user(open_state):
    """Normally the gate registered the chat already; the save still works if it didn't."""
    bot = StubBot()

    tap(open_state, bot, "t:science")

    assert saved_topics(open_state) == ("ai",)


def test_topic_last_one_cannot_be_removed(open_state):
    pipeline.save_user_topics(open_state.db_path, CHAT, ["science"], NOW)
    bot = StubBot()

    tap(open_state, bot, "t:science")

    assert bot.answers == [("cb1", app.KEEP_ONE_TOPIC, True)]
    assert saved_topics(open_state) == ("science",)
    assert bot.markups == []


def test_topic_last_default_cannot_be_removed_and_nothing_is_saved(open_state):
    open_state.default_topics = ("ai",)
    register_users(open_state, CHAT)
    bot = StubBot()

    tap(open_state, bot, "t:ai")

    assert bot.answers == [("cb1", app.KEEP_ONE_TOPIC, True)]
    assert saved_topics(open_state) is None


@pytest.mark.parametrize("data", ["t:../x", "t:", "x:ai", "t:sports", "t:AI", "t:ai ", "t:done:x", ""])
def test_topic_forged_data_is_answered_silently_and_saves_nothing(open_state, data):
    register_users(open_state, CHAT)
    bot = StubBot()

    tap(open_state, bot, data)

    assert bot.answers == [("cb1", None, False)]
    assert saved_topics(open_state) is None
    assert bot.markups == [] and bot.edits == [] and bot.sent == []


def test_topic_done_answers_first_then_confirms_without_saving(open_state, monkeypatch):
    register_users(open_state, CHAT)
    bot = StubBot()
    answered_before_lookup = []
    real = pipeline.get_user

    def spy(db_path, chat_id):
        answered_before_lookup.append(len(bot.answers))
        return real(db_path, chat_id)

    monkeypatch.setattr(app.pipeline, "get_user", spy)

    tap(open_state, bot, "t:done")

    assert answered_before_lookup == [1]
    assert bot.answers == [("cb1", None, False)]
    ((text, kwargs),) = bot.edits
    assert text == app.topics_confirmation([AI, SCIENCE])
    assert (kwargs["chat_id"], kwargs["message_id"]) == (CHAT, 900)
    assert saved_topics(open_state) is None  # untouched user keeps the defaults (NULL)


def test_topic_done_confirms_the_users_choice(open_state):
    pipeline.save_user_topics(open_state.db_path, CHAT, ["science"], NOW)
    bot = StubBot()

    tap(open_state, bot, "t:done")

    assert bot.edits[0][0].startswith("You'll get: Science.")


def test_topics_confirmation_lists_labels():
    assert app.topics_confirmation([AI, SCIENCE]).startswith("You'll get: AI & Tech, Science. ")


def test_topic_toggle_with_a_too_old_query_is_still_saved(open_state, caplog):
    register_users(open_state, CHAT)
    bot = StubBot(answer_error=BadRequest("Query is too old and response timeout expired or query id is invalid"))

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        tap(open_state, bot, "t:ai")  # no exception: on_error (and its "Something went wrong") never runs

    assert saved_topics(open_state) == ("science",)
    assert len(bot.markups) == 1
    assert bot.sent == []
    assert "could not answer a button tap" in caplog.text


def test_topic_done_with_a_too_old_query_still_confirms(open_state):
    register_users(open_state, CHAT)
    bot = StubBot(answer_error=BadRequest("Query is too old"))

    tap(open_state, bot, "t:done")

    assert len(bot.edits) == 1


def test_topic_lookup_failure_still_answers_the_query(open_state, monkeypatch):
    def fail(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "get_user", fail)
    bot = StubBot()

    with pytest.raises(sqlite3.OperationalError):
        tap(open_state, bot, "t:ai")

    assert bot.answers == [("cb1", None, False)]
    assert bot.markups == []


def test_topic_save_failure_still_answers_the_query(open_state, monkeypatch):
    def fail(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "save_user_topics", fail)
    register_users(open_state, CHAT)
    bot = StubBot()

    with pytest.raises(sqlite3.OperationalError):
        tap(open_state, bot, "t:ai")

    assert bot.answers == [("cb1", None, False)]
    assert bot.markups == []


def test_topic_keyboard_edit_failure_is_only_logged(open_state, caplog):
    register_users(open_state, CHAT)
    bot = StubBot(markup_error=BadRequest("Message to edit not found"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        tap(open_state, bot, "t:ai")

    assert saved_topics(open_state) == ("science",)
    assert "could not update the topic picker" in caplog.text


def test_topic_done_edit_failure_is_only_logged(open_state, caplog):
    register_users(open_state, CHAT)
    bot = StubBot(edit_error=BadRequest("Message is not modified"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        tap(open_state, bot, "t:done")

    assert "could not update the topic picker" in caplog.text


@pytest.mark.parametrize(
    "data, expected",
    [("t:ai", "ai"), ("t:science", "science"), ("t:done", "done"), ("t:sports", None), ("t:", None),
     ("t:../x", None), ("x:ai", None), ("ai", None), ("", None), (None, None)],
)
def test_parse_topic_callback(data, expected):
    assert app.parse_topic_callback(data, [AI, SCIENCE]) == expected


def test_stale_callback_is_answered(open_state):
    bot = StubBot()

    run(app.stale_callback(make_callback(bot, "old:button"), make_context(bot, open_state)))

    assert bot.answers == [("cb1", None, False)]
    assert bot.sent == []


def test_build_application_routes_picker_taps_and_other_buttons(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)
    picker, forget, tz, stories, stale = [h for h in application.handlers[0] if isinstance(h, CallbackQueryHandler)]
    bot = StubBot()

    assert picker.callback is app.topic_callback and stale.callback is app.stale_callback
    assert forget.callback is app.forget_callback and forget.check_update(make_callback(bot, "forget:yes"))
    assert tz.callback is app.timezone_callback and tz.check_update(make_callback(bot, "tz:Asia/Tokyo"))
    assert stories.callback is app.stories_callback and stories.check_update(make_callback(bot, "stories:3"))
    assert picker.check_update(make_callback(bot, "t:ai"))
    assert not picker.check_update(make_callback(bot, "x:ai"))
    assert stale.check_update(make_callback(bot, "x:ai"))


def test_build_application_rejects_an_unknown_access_mode(tmp_path):
    with pytest.raises(ValueError, match="access mode"):
        build(tmp_path / "x.sqlite", with_jobs=False, access_mode="closed")


def test_build_application_defaults_to_open_mode(tmp_path):
    state = build(tmp_path / "x.sqlite", with_jobs=False).bot_data[STATE_KEY]

    assert state.access_mode == "open"
    assert state.admin_chat_ids == frozenset()


# user_topics / topic_recipients


def test_user_topics_no_user_gets_every_topic(open_state):
    assert open_state.user_topics(None) == [AI, SCIENCE]


@pytest.mark.parametrize("topics", [None, (), ("sports",), ("sports", "weather")])
def test_user_topics_null_empty_or_stale_choice_gets_the_defaults(open_state, topics):
    open_state.default_topics = ("science",)

    assert open_state.user_topics(make_user(1, topics)) == [SCIENCE]


def test_user_topics_skips_stale_keys_but_keeps_valid_ones(open_state):
    assert open_state.user_topics(make_user(1, ("sports", "science"))) == [SCIENCE]


def test_user_topics_are_in_catalog_order(open_state):
    assert open_state.user_topics(make_user(1, ("science", "ai"))) == [AI, SCIENCE]


@pytest.mark.parametrize("defaults", [("nope",), ()])
def test_user_topics_defaults_matching_nothing_mean_every_topic(open_state, defaults):
    open_state.default_topics = defaults

    assert open_state.user_topics(None) == [AI, SCIENCE]


def test_topic_recipients_follow_each_users_choice(open_state):
    users = [make_user(1, ("ai",)), make_user(2, ("science",)), make_user(3)]

    assert app.topic_recipients(open_state, users, AI) == [1, 3]
    assert app.topic_recipients(open_state, users, SCIENCE) == [2, 3]


def test_topic_recipients_in_allowlist_mode_only_allowed_chats_and_admins(state):
    state.allowed_chat_ids = frozenset({1})
    state.admin_chat_ids = frozenset({3})
    users = [make_user(1), make_user(2), make_user(3)]

    assert app.topic_recipients(state, users, AI) == [1, 3]


# digest_job with users


def choose(state, chat_id, *topics):
    pipeline.save_user_topics(state.db_path, chat_id, list(topics), NOW)


def test_digest_job_sends_each_topic_to_its_recipients_only(open_state, ai_clusters):
    choose(open_state, 1, "ai")
    choose(open_state, 2, "science")
    register_users(open_state, 3)  # no choice: every topic
    bot = StubBot()

    run(app.digest_job(make_context(bot, open_state)))

    assert len(bot.texts(1)) == 3 and bot.texts(1)[0].startswith("<b>AI &amp; Tech</b>")
    assert len(bot.texts(2)) == 1 and bot.texts(2)[0].startswith("<b>Science</b>")
    assert len(bot.texts(3)) == 4
    assert open_state.llm.call_count == 1


def test_digest_job_skips_a_topic_nobody_gets_without_building_it(open_state, ai_clusters, caplog):
    choose(open_state, 1, "science")
    bot = StubBot()

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(app.digest_job(make_context(bot, open_state)))

    assert open_state.llm.call_count == 0
    assert pipeline.find_today_digest(open_state.db_path, "ai", NOW, PARIS) is None
    assert bot.texts(1)[0].startswith("<b>Science</b>")
    assert "ai: no recipients" in caplog.text


def test_digest_job_skips_inactive_users(open_state, ai_clusters):
    register_users(open_state, 1, 2)
    pipeline.deactivate_user(open_state.db_path, 2)
    bot = StubBot()

    run(app.digest_job(make_context(bot, open_state)))

    assert bot.send_attempts.count(2) == 0
    assert len(bot.texts(1)) == 4


def test_digest_job_forbidden_marks_the_user_inactive_and_others_continue(open_state, ai_clusters, caplog):
    register_users(open_state, 1, 2)
    open_state.seen.update({1: NOW, 2: NOW})
    bot = StubBot(fail_for={1: Forbidden("Forbidden: bot was blocked by the user")})

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(app.digest_job(make_context(bot, open_state)))

    assert user_of(open_state, 1).active is False
    assert 1 not in open_state.seen and 2 in open_state.seen
    assert bot.send_attempts.count(1) == 1  # not tried again for the next topic
    assert len(bot.texts(2)) == 4  # AI header + 2 stories, then science
    assert "blocked the bot" in caplog.text


def test_user_who_blocked_the_bot_is_reactivated_by_their_next_message(open_state, ai_clusters):
    register_users(open_state, 1)
    open_state.seen[1] = NOW
    bot = StubBot(fail_for={1: Forbidden("Forbidden: bot was blocked by the user")})
    run(app.digest_job(make_context(bot, open_state)))

    assert passes(open_state, make_update(StubBot(), "I'm back", chat_id=1), StubBot())

    assert user_of(open_state, 1).active is True
    assert open_state.seen[1] == NOW


def test_digest_job_deactivation_failure_is_only_logged(open_state, ai_clusters, monkeypatch, caplog):
    def fail(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "deactivate_user", fail)
    register_users(open_state, 1, 2)
    bot = StubBot(fail_for={1: Forbidden("Forbidden: bot was blocked by the user")})

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.digest_job(make_context(bot, open_state)))

    assert len(bot.texts(2)) == 4
    assert "could not mark the user inactive" in caplog.text


def test_digest_job_user_listing_failure_skips_only_that_topic(open_state, ai_clusters, monkeypatch, caplog):
    register_users(open_state, 1)
    real = pipeline.list_active_users
    calls = []

    def flaky(db_path):
        calls.append(db_path)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(db_path)

    monkeypatch.setattr(app.pipeline, "list_active_users", flaky)
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.digest_job(make_context(bot, open_state)))

    assert [t[:15] for t in bot.texts(1)] == ["<b>Science</b> "]
    assert "could not list the digest's recipients" in caplog.text


def test_digest_command_without_argument_sends_the_users_topics(open_state, ai_clusters):
    choose(open_state, CHAT, "science")
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, open_state)))

    assert not any("AI &amp; Tech" in t for t in bot.texts())
    assert any(t.startswith("<b>Science</b>") for t in bot.texts())
    assert open_state.llm.call_count == 0


# digest_lock: held while building, not while sending


class GatedBot(StubBot):
    """``send_message`` to ``held_chat`` waits until ``release`` is set (events made inside the loop)."""

    def __init__(self, held_chat, **kwargs):
        super().__init__(**kwargs)
        self.held_chat = held_chat
        self.entered = self.release = None

    async def send_message(self, chat_id=None, text=None, **kwargs):
        if chat_id == self.held_chat and not self.release.is_set():
            self.entered.set()
            await self.release.wait()
        return await super().send_message(chat_id, text, **kwargs)


def test_digest_command_is_not_held_up_by_the_jobs_send(open_state, ai_clusters):
    choose(open_state, 1, "ai")
    bot = GatedBot(held_chat=1)

    async def scenario():
        bot.entered, bot.release = asyncio.Event(), asyncio.Event()
        job = asyncio.create_task(app.digest_job(make_context(bot, open_state)))
        await asyncio.wait_for(bot.entered.wait(), 5)  # the job is now sending to chat 1
        lock_free = not open_state.digest_lock.locked()
        await asyncio.wait_for(
            app.digest_command(make_update(bot, "/digest ai"), make_context(bot, open_state, args=["ai"])), 5
        )
        mine = list(bot.texts(CHAT))
        bot.release.set()
        await job
        return lock_free, mine

    lock_free, mine = run(scenario())

    assert lock_free
    assert len(mine) == 3 and "Top 2 stories" in mine[0]  # no "being built" or "Building" note
    assert len(bot.texts(1)) == 3
    assert open_state.llm.call_count == 1


def test_digest_command_and_job_racing_on_an_unbuilt_topic_build_it_once(open_state, ai_clusters, monkeypatch):
    """The build waits (briefly) for a second lookup: without the lock, the second caller would build too."""
    choose(open_state, 1, "ai")
    bot = StubBot()
    real_find, real_build = pipeline.find_today_digest, pipeline.build_today_digest
    finds, builds, second_find = [], [], threading.Event()

    def find(*args):
        finds.append(args[1])
        if len(finds) >= 2:
            second_find.set()
        return real_find(*args)

    def build(*args):
        builds.append(args[3].key)
        second_find.wait(0.3)  # times out under the lock: the second lookup waits for this build
        return real_build(*args)

    monkeypatch.setattr(app.pipeline, "find_today_digest", find)
    monkeypatch.setattr(app.pipeline, "build_today_digest", build)

    async def scenario():
        await asyncio.gather(
            app.digest_command(make_update(bot, "/digest ai"), make_context(bot, open_state, args=["ai"])),
            app.digest_job(make_context(bot, open_state)),
        )

    run(scenario())

    assert builds == ["ai"]
    assert open_state.llm.call_count == 1
    assert any("Top 2 stories" in t for t in bot.texts(CHAT))
    assert any("Top 2 stories" in t for t in bot.texts(1))


def test_digest_lock_is_free_after_a_delivery(open_state, ai_clusters):
    run(app.deliver_topic(StubBot(), open_state, AI, [1]))

    assert not open_state.digest_lock.locked()


# post_init: users


def test_post_init_seeds_seen_with_active_users_and_syncs_admins(open_state):
    spy = ClientSpy()
    open_state.qdrant_factory = lambda: spy
    register_users(open_state, 1, 2)
    pipeline.deactivate_user(open_state.db_path, 2)

    try:
        run(app.post_init(lifecycle_app(open_state, StubBot())))
        assert open_state.seen == {1: NOW, ADMIN: NOW}
        assert user_of(open_state, ADMIN).is_admin is True
    finally:
        spy.real.close()


# --- M6 step 2: per-user delivery times, pause, privacy ----------------------------------------

from datetime import date, datetime, timezone  # noqa: E402

from briefly.bot.app import PendingTopic  # noqa: E402

UTC = timezone.utc
DEC15 = date(2026, 12, 15)  # a Tuesday


def utc(*args):
    return datetime(*args, tzinfo=UTC)


class Crash(BaseException):
    """Escapes every ``except Exception``: stands in for the process dying mid-send."""


@pytest.fixture
def tick_state(open_state):
    """Open mode, room for everyone, a settable clock (starts at NOW: Monday 11:00 Paris)."""
    open_state.max_users = 100
    open_state.clock = Clock(NOW)
    return open_state


@pytest.fixture
def builds(monkeypatch):
    """Digest builds: topics in ``builds.failing`` raise; others save a one-story digest. ``calls`` lists them."""
    ctl = SimpleNamespace(failing=set(), calls=[])

    def fake_build(db_path, qdrant, llm, topic, now, tz):
        ctl.calls.append(topic.key)
        if topic.key in ctl.failing:
            raise LLMError("Gemini is down")
        conn = db.connect(db_path)
        try:
            seed_digest(conn, topic=topic.key, created_at=now, stories=((("BBC", True),),))
        finally:
            conn.close()
        return pipeline.find_today_digest(db_path, topic.key, now, tz)

    monkeypatch.setattr(app.pipeline, "build_today_digest", fake_build)
    return ctl


def tick(state, at, bot=None):
    """One digest tick at ``at``; return the bot (a fresh StubBot unless given)."""
    bot = bot or StubBot()
    state.clock.now = at
    run(app.digest_job(make_context(bot, state)))
    return bot


HEADERS = {"<b>AI &amp; Tech</b>": "ai", "<b>Science</b>": "science"}


def topics_sent(bot, chat_id):
    """The topics whose header reached ``chat_id``, in order."""
    return [key for text in bot.texts(chat_id) for prefix, key in HEADERS.items() if text.startswith(prefix)]


def served(bot):
    """Chats that received at least one digest header."""
    return {chat for chat, text, _ in bot.sent if any(text.startswith(p) for p in HEADERS)}


def last_day(state, chat_id):
    return user_of(state, chat_id).last_digest_on


def subscribe(state, chat_id, *topics, at=None, tz=None, paused=False):
    """Register ``chat_id`` (on Monday) with topics, an optional time and timezone."""
    choose(state, chat_id, *(topics or ("ai",)))
    if at is not None:
        pipeline.save_digest_time(state.db_path, chat_id, at, NOW)
    if tz is not None:
        pipeline.save_timezone(state.db_path, chat_id, tz, NOW, PARIS)
    if paused:
        pipeline.save_paused(state.db_path, chat_id, True, NOW)


# digest tick: who is served when


def test_tick_serves_each_user_at_their_own_local_time(tick_state, builds):
    subscribe(tick_state, 1)  # 08:00 Paris = 07:00 UTC
    subscribe(tick_state, 2, at="09:30")  # 08:30 UTC
    subscribe(tick_state, 3, tz="Europe/London")  # 08:00 UTC
    subscribe(tick_state, 4, tz="America/New_York")  # 13:00 UTC

    schedule = [
        (utc(2026, 12, 15, 6, 45), set()),
        (utc(2026, 12, 15, 7, 0), {1}),
        (utc(2026, 12, 15, 7, 15), set()),
        (utc(2026, 12, 15, 8, 0), {3}),
        (utc(2026, 12, 15, 8, 30), {2}),
        (utc(2026, 12, 15, 12, 45), set()),
        (utc(2026, 12, 15, 13, 0), {4}),
        (utc(2026, 12, 15, 13, 15), set()),
    ]
    got = [(at, served(tick(tick_state, at))) for at, _ in schedule]

    assert got == schedule
    assert [last_day(tick_state, c) for c in (1, 2, 3, 4)] == [DEC15] * 4
    assert builds.calls == ["ai"]  # built once, shared by everyone


def test_tick_serves_a_user_once_per_local_day(tick_state, builds):
    subscribe(tick_state, 1)

    first = tick(tick_state, utc(2026, 12, 15, 7, 0))
    again = [tick(tick_state, utc(2026, 12, 15, h, m)) for h, m in ((7, 15), (12, 0), (22, 45))]
    next_day = tick(tick_state, utc(2026, 12, 16, 7, 0))

    assert served(first) == {1}
    assert all(b.sent == [] for b in again)
    assert served(next_day) == {1}
    assert last_day(tick_state, 1) == date(2026, 12, 16)
    assert builds.calls == ["ai", "ai"]  # one build per server day


def test_tick_tokyo_morning_uses_the_tokyo_day(tick_state, builds):
    subscribe(tick_state, 1, tz="Asia/Tokyo")

    before = tick(tick_state, utc(2026, 12, 15, 22, 45))  # 07:45 JST Dec 16
    at = tick(tick_state, utc(2026, 12, 15, 23, 0))  # 08:00 JST Dec 16

    assert before.sent == []
    assert served(at) == {1}
    assert last_day(tick_state, 1) == date(2026, 12, 16)


def test_tick_catches_up_after_downtime_within_the_day(tick_state, builds):
    subscribe(tick_state, 1)  # 08:00
    subscribe(tick_state, 2, at="09:30")
    subscribe(tick_state, 3, at="18:00")  # not yet

    bot = tick(tick_state, utc(2026, 12, 15, 10, 0))  # first tick after a restart: 11:00 Paris

    assert served(bot) == {1, 2}
    assert last_day(tick_state, 3) is None


def test_tick_skips_paused_users_without_building(tick_state, builds):
    subscribe(tick_state, 1, paused=True)

    bot = tick(tick_state, utc(2026, 12, 15, 9, 0))

    assert bot.sent == [] and builds.calls == []
    assert last_day(tick_state, 1) is None


def test_tick_paused_user_is_skipped_but_others_served(tick_state, builds):
    subscribe(tick_state, 1, paused=True)
    subscribe(tick_state, 2)

    assert served(tick(tick_state, utc(2026, 12, 15, 9, 0))) == {2}


def test_tick_resumed_user_is_served_again(tick_state, builds):
    subscribe(tick_state, 1, paused=True)
    tick(tick_state, utc(2026, 12, 15, 9, 0))

    pipeline.save_paused(tick_state.db_path, 1, False, NOW)

    assert served(tick(tick_state, utc(2026, 12, 15, 9, 15))) == {1}


def test_tick_skips_a_topic_the_chat_already_has(tick_state, builds, seed_conn):
    """Chat 1 got the AI digest by /digest this morning: the tick sends it Science only, and counts the day."""
    for chat in (1, 2):
        subscribe(tick_state, chat, "ai", "science")
    subscribe(tick_state, 3, "ai")
    seed_digest(seed_conn, topic="ai", created_at=utc(2026, 12, 15, 6, 0))
    story_id = pipeline.find_today_digest(tick_state.db_path, "ai", utc(2026, 12, 15, 6, 0), PARIS).stories[0].id
    pipeline.record_story_messages(tick_state.db_path, [(1, 10, story_id), (3, 11, story_id)], utc(2026, 12, 15, 6, 5))

    bot = tick(tick_state, utc(2026, 12, 15, 7, 0))

    assert topics_sent(bot, 1) == ["science"]
    assert topics_sent(bot, 2) == ["ai", "science"]
    assert topics_sent(bot, 3) == []
    assert [last_day(tick_state, c) for c in (1, 2, 3)] == [DEC15] * 3


def test_tick_writes_the_deliveries_once_at_the_end(tick_state, builds, monkeypatch):
    for chat in (1, 2):
        subscribe(tick_state, chat, "ai", "science")
    calls, during = [], []
    real = pipeline.mark_delivered

    def spy(db_path, deliveries):
        calls.append(list(deliveries))
        real(db_path, deliveries)

    class Watcher(StubBot):
        async def send_message(self, chat_id=None, text=None, **kwargs):
            during.append(pipeline.get_user(tick_state.db_path, chat_id).last_digest_on)
            return await super().send_message(chat_id, text, **kwargs)

    monkeypatch.setattr(app.pipeline, "mark_delivered", spy)

    tick(tick_state, utc(2026, 12, 15, 7, 0), Watcher())

    assert calls == [[(1, DEC15), (2, DEC15)]]
    assert during and set(during) == {None}  # nothing recorded while sending


def test_tick_crash_mid_run_resends_only_the_missing_topics(tick_state, builds):
    for chat in (1, 2):
        subscribe(tick_state, chat, "ai", "science")

    class CrashOnScience(StubBot):
        crashed = False

        async def send_message(self, chat_id=None, text=None, **kwargs):
            if text.startswith("<b>Science</b>") and not self.crashed:
                self.crashed = True
                raise Crash
            return await super().send_message(chat_id, text, **kwargs)

    first = CrashOnScience()
    with pytest.raises(Crash):
        tick(tick_state, utc(2026, 12, 15, 7, 0), first)

    assert topics_sent(first, 1) == ["ai"] and topics_sent(first, 2) == ["ai"]
    assert last_day(tick_state, 1) is None and last_day(tick_state, 2) is None
    assert tick_state.sending == set() and not tick_state.delivery_lock.locked()

    second = tick(tick_state, utc(2026, 12, 15, 7, 15))

    assert topics_sent(second, 1) == ["science"] and topics_sent(second, 2) == ["science"]
    assert last_day(tick_state, 1) == DEC15 and last_day(tick_state, 2) == DEC15
    assert sorted(builds.calls) == ["ai", "science"]


def test_tick_skipped_while_the_previous_tick_still_runs(tick_state, builds, caplog):
    subscribe(tick_state, 1)
    tick_state.clock.now = utc(2026, 12, 15, 7, 0)
    bot = StubBot()

    async def scenario():
        async with tick_state.delivery_lock:
            await app.digest_job(make_context(bot, tick_state))

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        run(scenario())

    assert bot.sent == [] and builds.calls == []
    assert "still sending" in caplog.text
    assert last_day(tick_state, 1) is None


def test_tick_overlapping_ticks_send_once(tick_state, builds):
    subscribe(tick_state, 1)
    tick_state.clock.now = utc(2026, 12, 15, 7, 0)
    bot = GatedBot(held_chat=1)

    async def scenario():
        bot.entered, bot.release = asyncio.Event(), asyncio.Event()
        first = asyncio.create_task(app.digest_job(make_context(bot, tick_state)))
        await asyncio.wait_for(bot.entered.wait(), 5)
        await app.digest_job(make_context(bot, tick_state))  # returns at once: skipped
        bot.release.set()
        await first

    run(scenario())

    assert topics_sent(bot, 1) == ["ai"]
    assert not tick_state.delivery_lock.locked()


def test_idle_tick_builds_nothing_and_logs_quietly(tick_state, builds, caplog):
    subscribe(tick_state, 1)

    with caplog.at_level(logging.INFO, logger="briefly.bot.app"):
        bot = tick(tick_state, utc(2026, 12, 15, 6, 0))  # 07:00 Paris: nobody due

    assert bot.sent == [] and builds.calls == []
    assert "digest tick" not in caplog.text and "no recipients" not in caplog.text


# previous-day fallback before DIGEST_EARLIEST_BUILD_TIME


def test_tick_before_the_earliest_build_time_sends_the_previous_days_digest(tick_state, builds, seed_conn):
    seed_digest(seed_conn, topic="ai", created_at=NOW)  # Monday's digest
    subscribe(tick_state, 1, tz="Asia/Tokyo")

    bot = tick(tick_state, utc(2026, 12, 14, 23, 0))  # 08:00 JST Tuesday = 00:00 Paris Tuesday

    assert builds.calls == []
    assert bot.texts(1)[0].startswith("<b>AI &amp; Tech</b> · Monday 14 December")
    assert last_day(tick_state, 1) == DEC15  # Tokyo's day


def test_tick_before_the_earliest_build_time_without_a_previous_digest_builds(tick_state, builds):
    subscribe(tick_state, 1, tz="Asia/Tokyo")

    bot = tick(tick_state, utc(2026, 12, 14, 23, 0))

    assert builds.calls == ["ai"]
    assert bot.texts(1)[0].startswith("<b>AI &amp; Tech</b> · Tuesday 15 December")


def test_tick_at_the_earliest_build_time_builds_todays(tick_state, builds, seed_conn):
    seed_digest(seed_conn, topic="ai", created_at=NOW)
    subscribe(tick_state, 1, tz="Asia/Tokyo")

    bot = tick(tick_state, utc(2026, 12, 15, 4, 0))  # 05:00 Paris, 13:00 JST

    assert builds.calls == ["ai"]
    assert bot.texts(1)[0].startswith("<b>AI &amp; Tech</b> · Tuesday 15 December")


def test_tick_prefers_todays_digest_even_before_the_earliest_build_time(tick_state, builds, seed_conn):
    seed_digest(seed_conn, topic="ai", created_at=NOW)
    seed_digest(seed_conn, topic="ai", created_at=utc(2026, 12, 14, 23, 30))  # 00:30 Paris Tuesday
    subscribe(tick_state, 1, tz="Asia/Tokyo")

    bot = tick(tick_state, utc(2026, 12, 15, 0, 0))  # 01:00 Paris

    assert builds.calls == []
    assert bot.texts(1)[0].startswith("<b>AI &amp; Tech</b> · Tuesday 15 December")


def test_digest_command_before_the_earliest_build_time_builds_todays(tick_state, builds, seed_conn):
    """Only the scheduled tick falls back: /digest always means today's."""
    seed_digest(seed_conn, topic="ai", created_at=NOW)
    subscribe(tick_state, CHAT)
    tick_state.clock.now = utc(2026, 12, 14, 23, 30)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, tick_state, args=["ai"])))

    assert builds.calls == ["ai"]


# failed scheduled builds


def test_failed_build_is_pending_and_nobody_is_marked(tick_state, builds):
    subscribe(tick_state, 1)
    builds.failing = {"ai"}

    bot = tick(tick_state, utc(2026, 12, 15, 7, 0))

    assert bot.sent == []
    pending = tick_state.pending[(DEC15, "ai")]
    assert (pending.chats, pending.failures) == ({1}, 1)
    assert last_day(tick_state, 1) is None


def test_failed_build_is_retried_next_tick_for_the_owed_chats_only(tick_state, builds):
    subscribe(tick_state, 1, "ai", "science")
    subscribe(tick_state, 3, "science")
    builds.failing = {"ai"}

    first = tick(tick_state, utc(2026, 12, 15, 7, 0))

    assert topics_sent(first, 1) == ["science"] and topics_sent(first, 3) == ["science"]
    assert last_day(tick_state, 1) == DEC15  # got some of its topics: owed only the failed one
    assert tick_state.pending[(DEC15, "ai")].chats == {1}

    builds.failing = set()
    second = tick(tick_state, utc(2026, 12, 15, 7, 15))

    assert topics_sent(second, 1) == ["ai"]
    assert second.texts(3) == []
    assert tick_state.pending == {}


def test_failed_build_success_clears_the_pending_entry(tick_state, builds):
    subscribe(tick_state, 1)
    builds.failing = {"ai"}
    tick(tick_state, utc(2026, 12, 15, 7, 0))
    builds.failing = set()

    bot = tick(tick_state, utc(2026, 12, 15, 7, 15))

    assert topics_sent(bot, 1) == ["ai"]
    assert tick_state.pending == {}
    assert last_day(tick_state, 1) == DEC15


def test_failed_build_pending_chat_since_paused_is_not_retried(tick_state, builds):
    subscribe(tick_state, 1, "ai", "science")
    builds.failing = {"ai"}
    tick(tick_state, utc(2026, 12, 15, 7, 0))
    pipeline.save_paused(tick_state.db_path, 1, True, NOW)
    builds.failing = set()

    bot = tick(tick_state, utc(2026, 12, 15, 7, 15))

    assert bot.sent == [] and builds.calls.count("ai") == 1
    assert tick_state.pending == {}


def test_failed_build_gives_up_with_a_note_to_reachable_chats_only(tick_state, builds):
    for chat in (1, 2, 3, 4):
        subscribe(tick_state, chat)
    builds.failing = {"ai"}
    ticks = [utc(2026, 12, 15, 7, 0) + timedelta(minutes=15 * k) for k in range(config.DIGEST_BUILD_RETRY_TICKS)]

    bots = [tick(tick_state, ticks[0])]
    pipeline.save_paused(tick_state.db_path, 2, True, NOW)
    tick_state.forgotten.add(3)
    pipeline.deactivate_user(tick_state.db_path, 4)
    bots += [tick(tick_state, at) for at in ticks[1:]]

    assert all(b.sent == [] for b in bots[:-1])
    note = app.build_failed_text(AI)
    assert [(c, t) for c, t, _ in bots[-1].sent] == [(1, note)]
    assert "/digest ai" in note
    assert tick_state.pending == {}
    assert last_day(tick_state, 1) == DEC15
    assert [last_day(tick_state, c) for c in (2, 4)] == [None, None]


def test_failed_build_gives_up_only_once(tick_state, builds):
    subscribe(tick_state, 1)
    builds.failing = {"ai"}
    for k in range(config.DIGEST_BUILD_RETRY_TICKS):
        tick(tick_state, utc(2026, 12, 15, 7, 0) + timedelta(minutes=15 * k))

    later = tick(tick_state, utc(2026, 12, 15, 9, 0))

    assert later.sent == []
    assert tick_state.pending == {}


def test_give_up_in_the_same_tick_still_delivers_a_later_topic(tick_state, builds):
    subscribe(tick_state, 1, "ai", "science")
    builds.failing = {"ai", "science"}
    ticks = [utc(2026, 12, 15, 7, 0) + timedelta(minutes=15 * k) for k in range(config.DIGEST_BUILD_RETRY_TICKS)]
    for at in ticks[:-1]:
        tick(tick_state, at)
    builds.failing = {"ai"}

    bot = tick(tick_state, ticks[-1])

    assert bot.texts(1)[0] == app.build_failed_text(AI)
    assert topics_sent(bot, 1) == ["science"]
    assert last_day(tick_state, 1) == DEC15
    assert tick_state.pending == {}


def test_user_due_late_in_a_retry_run_gets_their_own_attempts(tick_state, builds):
    subscribe(tick_state, 1)  # 08:00 Paris: four attempts, 08:00 to 08:45
    subscribe(tick_state, 2, at="08:45")  # due only at the last of chat 1's attempts
    builds.failing = {"ai"}
    ticks = [utc(2026, 12, 15, 7, 0) + timedelta(minutes=15 * k) for k in range(config.DIGEST_BUILD_RETRY_TICKS)]
    last = [tick(tick_state, at) for at in ticks][-1]
    builds.failing = set()  # Gemini is back at 09:00

    recovered = tick(tick_state, ticks[-1] + timedelta(minutes=15))

    assert last.texts(1) == [app.build_failed_text(AI)]  # chat 1 had its four tries
    assert last.texts(2) == []  # chat 2 had one: not given up yet
    assert topics_sent(recovered, 2) == ["ai"]


def test_failed_build_retry_ticks_follow_the_config(tick_state, builds, monkeypatch):
    monkeypatch.setattr(config, "DIGEST_BUILD_RETRY_TICKS", 2)
    subscribe(tick_state, 1)
    builds.failing = {"ai"}

    first = tick(tick_state, utc(2026, 12, 15, 7, 0))
    second = tick(tick_state, utc(2026, 12, 15, 7, 15))

    assert first.sent == []
    assert second.texts(1) == [app.build_failed_text(AI)]


def test_expire_pending_at_the_day_change_notes_reachable_chats(tick_state, builds):
    subscribe(tick_state, 1)
    subscribe(tick_state, 2, paused=True)
    subscribe(tick_state, 3)
    pipeline.deactivate_user(tick_state.db_path, 3)
    monday = date(2026, 12, 14)
    tick_state.pending[(monday, "ai")] = PendingTopic(chats={1, 2, 3, 5}, failures=2)
    tick_state.pending[(monday, "gone")] = PendingTopic(chats={1}, failures=1)  # topic since removed

    bot = tick(tick_state, utc(2026, 12, 15, 6, 0))  # Tuesday 07:00 Paris: nobody due yet

    assert [(c, t) for c, t, _ in bot.sent] == [(1, app.build_failed_text(AI))]
    assert tick_state.pending == {}
    assert builds.calls == []


def test_expire_pending_same_day_keeps_the_entry(tick_state, builds):
    tick_state.pending[(DEC15, "ai")] = PendingTopic(chats={1}, failures=1)

    run(app._expire_pending(StubBot(), tick_state, DEC15))

    assert (DEC15, "ai") in tick_state.pending


def test_expire_pending_skips_forgotten_chats(tick_state):
    subscribe(tick_state, 1)
    tick_state.forgotten.add(1)
    tick_state.pending[(date(2026, 12, 14), "ai")] = PendingTopic(chats={1}, failures=1)
    bot = StubBot()

    run(app._expire_pending(bot, tick_state, DEC15))

    assert bot.sent == [] and tick_state.pending == {}


# new users: today skipped once their (default) time has passed


def test_gate_new_user_after_the_default_time_skips_today(tick_state, builds):
    bot = StubBot()
    tick_state.clock.now = utc(2026, 12, 15, 10, 0)  # 11:00 Paris

    assert passes(tick_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert last_day(tick_state, NEWCOMER) == DEC15
    assert tick(tick_state, utc(2026, 12, 15, 10, 15)).sent == []


def test_gate_new_user_before_the_default_time_gets_todays(tick_state, builds):
    bot = StubBot()
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)  # 07:00 Paris

    assert passes(tick_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert last_day(tick_state, NEWCOMER) is None
    assert served(tick(tick_state, utc(2026, 12, 15, 7, 0))) == {NEWCOMER}


def test_gate_existing_user_keeps_their_delivery_record(tick_state):
    subscribe(tick_state, 1)
    bot = StubBot()
    tick_state.clock.now = utc(2026, 12, 15, 10, 0)

    assert passes(tick_state, make_update(bot, "hello", chat_id=1), bot)

    assert last_day(tick_state, 1) is None


# send_topic


def outgoing():
    return [OutgoingMessage("<b>AI &amp; Tech</b> · header"), OutgoingMessage("story")]


def test_send_topic_calls_on_delivered_for_successful_chats_only(state):
    bot = StubBot(fail_for={2: Forbidden("blocked"), 3: RuntimeError("network")})
    delivered = []

    async def record(chat_id):
        delivered.append(chat_id)

    result = run(app.send_topic(bot, state, AI, outgoing(), [1, 2, 3, 4], on_delivered=record))

    assert result == [1, 4]
    assert delivered == [1, 4]


def test_send_topic_skips_chats_being_sent_and_forgotten_chats(state):
    state.sending.add(2)
    state.forgotten.add(3)
    bot = StubBot()

    result = run(app.send_topic(bot, state, AI, outgoing(), [1, 2, 3]))

    assert result == [1]
    assert set(bot.send_attempts) == {1}
    assert state.sending == {2}  # another send's chat: left alone


def test_send_topic_marks_the_chat_as_sending_while_it_sends(state):
    seen = []

    class Watcher(StubBot):
        async def send_message(self, chat_id=None, text=None, **kwargs):
            seen.append(set(state.sending))
            return await super().send_message(chat_id, text, **kwargs)

    run(app.send_topic(Watcher(), state, AI, outgoing(), [1, 2]))

    assert seen == [{1}, {1}, {2}, {2}]
    assert state.sending == set()


@pytest.mark.parametrize("error", [None, Forbidden("blocked"), RuntimeError("network"), TelegramError("x")])
def test_send_topic_always_clears_sending(state, error):
    bot = StubBot(fail_for={1: error} if error else None)

    run(app.send_topic(bot, state, AI, outgoing(), [1]))

    assert state.sending == set()


def test_send_topic_cancelled_mid_send_clears_sending(state):
    bot = GatedBot(held_chat=1)

    async def scenario():
        bot.entered, bot.release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(app.send_topic(bot, state, AI, outgoing(), [1]))
        await asyncio.wait_for(bot.entered.wait(), 5)
        during = set(state.sending)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return during

    assert run(scenario()) == {1}
    assert state.sending == set()


def test_send_topic_on_delivered_runs_after_sending_is_cleared(state):
    seen = []

    async def record(chat_id):
        seen.append(chat_id in state.sending)

    run(app.send_topic(StubBot(), state, AI, outgoing(), [1], on_delivered=record))

    assert seen == [False]


# /digest and the daily record


def test_digest_command_without_args_records_todays_delivery(tick_state, builds):
    subscribe(tick_state, CHAT, "ai")
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)  # 07:00 Paris, before the 08:00 delivery
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert topics_sent(bot, CHAT) == ["ai"]
    assert last_day(tick_state, CHAT) == DEC15
    assert tick(tick_state, utc(2026, 12, 15, 7, 0)).sent == []  # the 08:00 tick doesn't resend


def test_digest_command_records_the_users_local_day(tick_state, builds):
    subscribe(tick_state, CHAT, "ai", tz="Asia/Tokyo")
    tick_state.clock.now = utc(2026, 12, 15, 20, 0)  # 21:00 Paris Tuesday, 05:00 JST Wednesday
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert last_day(tick_state, CHAT) == date(2026, 12, 16)


def test_digest_command_with_a_topic_does_not_record(tick_state, builds):
    subscribe(tick_state, CHAT, "ai", "science")
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, tick_state, args=["ai"])))

    assert last_day(tick_state, CHAT) is None
    later = tick(tick_state, utc(2026, 12, 15, 7, 0))
    assert topics_sent(later, CHAT) == ["science"]  # AI already there: only the missing topic


def test_digest_command_not_received_does_not_record(tick_state, builds):
    subscribe(tick_state, CHAT, "ai")
    builds.failing = {"ai"}
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert last_day(tick_state, CHAT) is None


def test_digest_command_record_failure_is_only_logged(tick_state, builds, monkeypatch, caplog):
    subscribe(tick_state, CHAT, "ai")

    def fail(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app.pipeline, "mark_delivered", fail)
    bot = StubBot()

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert topics_sent(bot, CHAT) == ["ai"]
    assert "could not record the /digest delivery" in caplog.text


def test_digest_command_while_the_tick_sends_to_the_chat(tick_state, builds):
    subscribe(tick_state, CHAT, "ai")
    tick_state.sending.add(CHAT)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert bot.texts() == ["Your daily digest is being sent right now."]
    assert builds.calls == []


# /time


def reply_of(bot):
    assert len(bot.sent) == 1
    return bot.sent[0][1]


def command(state, name, *args, bot=None):
    bot = bot or StubBot()
    handler = getattr(app, f"{name}_command")
    text = " ".join((f"/{name}", *args))
    run(handler(make_update(bot, text), make_context(bot, state, args=list(args))))
    return bot


def test_time_without_args_shows_the_time_zone_and_status(tick_state):
    subscribe(tick_state, CHAT)
    tick_state.clock.now = utc(2026, 12, 15, 5, 0)  # 06:00 Paris

    text = reply_of(command(tick_state, "time"))

    assert text.startswith("Your daily digest arrives at 08:00 (Europe/Paris): next one today at 08:00.")
    assert "/time 07:30" in text and "07:05 means 07:15" in text


def test_time_without_args_for_a_missing_user_registers_them_skipping_today(tick_state):
    """A /forget just before: the row is recreated, and at 11:00 today's delivery is skipped."""
    text = reply_of(command(tick_state, "time"))  # NOW: 11:00 Paris, no user row

    assert user_of(tick_state, CHAT) is not None
    assert last_day(tick_state, CHAT) == date(2026, 12, 14)
    assert "next one tomorrow at 08:00" in text


@pytest.mark.parametrize("value", ["25:00", "24:00", "7h30", "noon", "7:5"])
def test_time_invalid_value_is_refused_and_nothing_saved(tick_state, value):
    subscribe(tick_state, CHAT)

    text = reply_of(command(tick_state, "time", value))

    assert text == "Please give a time between 00:00 and 23:59, e.g. /time 07:30."
    assert user_of(tick_state, CHAT).digest_time is None


def test_time_sets_the_time_and_mentions_the_rounding(tick_state):
    subscribe(tick_state, CHAT)
    tick_state.clock.now = utc(2026, 12, 15, 4, 0)  # 05:00 Paris

    text = reply_of(command(tick_state, "time", "6:05"))

    assert user_of(tick_state, CHAT).digest_time == "06:05"
    assert text.startswith("Done: your daily digest now arrives at 06:05 (Europe/Paris): next one today at 06:05.")
    assert "06:05 means 06:15" in text


def test_time_on_a_tick_has_no_rounding_note(tick_state):
    subscribe(tick_state, CHAT)

    text = reply_of(command(tick_state, "time", "07:30"))

    assert user_of(tick_state, CHAT).digest_time == "07:30"
    assert "means" not in text


def test_time_after_the_last_tick_says_23_45(tick_state):
    subscribe(tick_state, CHAT)

    text = reply_of(command(tick_state, "time", "23:50"))

    assert "23:50 means 23:45" in text


def test_time_already_passed_today_says_it_arrives_now(tick_state):
    subscribe(tick_state, CHAT)  # never delivered; NOW is 11:00 Paris

    text = reply_of(command(tick_state, "time", "10:00"))

    assert "today's digest arrives within 15 minutes" in text


def test_time_in_the_users_timezone(tick_state):
    subscribe(tick_state, CHAT, tz="Asia/Tokyo")

    text = reply_of(command(tick_state, "time", "07:00"))

    assert "07:00 (Asia/Tokyo)" in text


def test_time_while_paused_reminds_to_resume(tick_state):
    subscribe(tick_state, CHAT, paused=True)

    text = reply_of(command(tick_state, "time", "07:30"))

    assert "paused (send /resume to restart it)" in text
    assert text.endswith("Your digest is paused: send /resume to get it again.")


def test_time_creates_a_missing_user(tick_state):
    command(tick_state, "time", "07:30")

    assert user_of(tick_state, CHAT).digest_time == "07:30"


# /timezone and the tz: buttons


def test_timezone_without_args_shows_the_zone_and_example_buttons(tick_state):
    subscribe(tick_state, CHAT)

    bot = command(tick_state, "timezone")

    text, kwargs = bot.sent[0][1], bot.sent[0][2]
    assert text.startswith("Your timezone is Europe/Paris: the digest arrives at 08:00 local time.")
    assert buttons(kwargs["reply_markup"]) == [(name, f"tz:{name}") for name in config.TIMEZONE_EXAMPLES]


def test_timezone_buttons_fit_the_callback_limit():
    assert all(len(data.encode()) <= 64 for _, data in buttons(app.timezone_keyboard()))


@pytest.mark.parametrize("typed", ["Europe/London", "europe/london", "EUROPE/LONDON"])
def test_timezone_sets_the_canonical_name(tick_state, typed):
    subscribe(tick_state, CHAT)

    text = reply_of(command(tick_state, "timezone", typed))

    assert user_of(tick_state, CHAT).timezone == "Europe/London"
    assert text.startswith("Done: your timezone is Europe/London, the digest arrives at 08:00:")


@pytest.mark.parametrize("typed", ["Mars/Olympus", "London", "../../etc/passwd", "Factory"])
def test_timezone_unknown_name_is_refused_and_nothing_saved(tick_state, typed):
    subscribe(tick_state, CHAT)

    text = reply_of(command(tick_state, "timezone", typed))

    assert text.startswith("I don't know that timezone.")
    assert user_of(tick_state, CHAT).timezone is None


def test_timezone_moving_east_after_todays_digest_is_not_resent(tick_state, builds):
    subscribe(tick_state, CHAT)
    tick(tick_state, utc(2026, 12, 15, 7, 0))  # Paris delivery, Tuesday
    tick_state.clock.now = utc(2026, 12, 15, 19, 0)  # 20:00 Paris = 04:00 JST Wednesday

    command(tick_state, "timezone", "Asia/Tokyo")

    assert last_day(tick_state, CHAT) == date(2026, 12, 16)
    assert tick(tick_state, utc(2026, 12, 15, 23, 0)).sent == []  # 08:00 JST Wednesday: already counted


def test_timezone_button_sets_it_and_edits_the_message(tick_state):
    subscribe(tick_state, CHAT)
    bot = StubBot()

    run(app.timezone_callback(make_callback(bot, "tz:Asia/Tokyo"), make_context(bot, tick_state)))

    assert user_of(tick_state, CHAT).timezone == "Asia/Tokyo"
    assert bot.answers == [("cb1", None, False)]
    assert len(bot.edits) == 1 and bot.edits[0][0].startswith("Done: your timezone is Asia/Tokyo")


def test_timezone_button_with_tampered_case_saves_the_canonical_name(tick_state):
    subscribe(tick_state, CHAT)
    bot = StubBot()

    run(app.timezone_callback(make_callback(bot, "tz:asia/TOKYO"), make_context(bot, tick_state)))

    assert user_of(tick_state, CHAT).timezone == "Asia/Tokyo"


@pytest.mark.parametrize("data", ["tz:", "tz:Mars/Olympus", "tz:../../etc/passwd", "tz:Factory"])
def test_timezone_button_unknown_or_tampered_is_answered_silently(tick_state, data):
    subscribe(tick_state, CHAT)
    bot = StubBot()

    run(app.timezone_callback(make_callback(bot, data), make_context(bot, tick_state)))

    assert bot.answers == [("cb1", None, False)]
    assert bot.edits == [] and bot.sent == []
    assert user_of(tick_state, CHAT).timezone is None


def test_timezone_button_edit_failure_is_only_logged(tick_state, caplog):
    subscribe(tick_state, CHAT)
    bot = StubBot(edit_error=BadRequest("Message is not modified"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        run(app.timezone_callback(make_callback(bot, "tz:Asia/Tokyo"), make_context(bot, tick_state)))

    assert user_of(tick_state, CHAT).timezone == "Asia/Tokyo"
    assert "could not edit the confirmation message" in caplog.text


# /pause and /resume


def test_pause_saves_and_confirms(tick_state):
    subscribe(tick_state, CHAT)

    assert reply_of(command(tick_state, "pause")) == app.PAUSED_TEXT
    assert user_of(tick_state, CHAT).paused is True


def test_pause_creates_a_missing_user(tick_state):
    command(tick_state, "pause")

    assert user_of(tick_state, CHAT).paused is True


def test_resume_saves_and_shows_the_status(tick_state):
    subscribe(tick_state, CHAT, paused=True)
    tick_state.clock.now = utc(2026, 12, 15, 5, 0)  # 06:00 Paris

    text = reply_of(command(tick_state, "resume"))

    assert user_of(tick_state, CHAT).paused is False
    assert text == "Daily digest resumed, at 08:00 (Europe/Paris): next one today at 08:00. Send /pause to stop it again."


def test_resume_after_the_time_says_it_arrives_now(tick_state):
    subscribe(tick_state, CHAT, paused=True)

    text = reply_of(command(tick_state, "resume"))  # 11:00 Paris, not delivered today

    assert "today's digest arrives within 15 minutes" in text


# /privacy


def test_privacy_text_states_retention_third_parties_and_forget(tick_state, monkeypatch):
    monkeypatch.setattr(config, "LOG_RETENTION_DAYS", 11)
    monkeypatch.setattr(config, "CHAT_TURN_RETENTION_DAYS", 23)

    bot = command(tick_state, "privacy")

    text, kwargs = bot.sent[0][1], bot.sent[0][2]
    assert kwargs["parse_mode"] == ParseMode.HTML
    assert "kept for 11 days" in text
    assert "deleted after 23 days" in text
    assert "Gemini" in text and "Tavily" in text
    assert "/forget" in text and "in the database" in text


# /forget


def forget_tap(state, data, bot=None):
    bot = bot or StubBot()
    run(app.forget_callback(make_callback(bot, data), make_context(bot, state)))
    return bot


@pytest.fixture
def chat_history(tick_state, seed_conn):
    """CHAT and chat 5 each have a user row, a story message and a question/answer exchange."""
    subscribe(tick_state, CHAT)
    subscribe(tick_state, 5)
    story_id = map_story(tick_state, seed_conn, message_id=77, chat_id=CHAT)
    pipeline.record_story_messages(tick_state.db_path, [(5, 77, story_id)], NOW)
    for chat in (CHAT, 5):
        pipeline.record_chat_exchange(
            tick_state.db_path, chat_id=chat, story_id=story_id, question="Why?", question_message_id=501,
            answer="Because.", answer_message_ids=[1001], asked_at=NOW, answered_at=NOW,
        )
    return story_id


def rows(state, table, chat_id):
    with pipeline.open_db(state.db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE chat_id = ?", (chat_id,)).fetchone()[0]


def test_forget_command_asks_for_confirmation(tick_state):
    bot = command(tick_state, "forget")

    text, kwargs = bot.sent[0][1], bot.sent[0][2]
    assert text == app.FORGET_CONFIRM
    assert [data for _, data in buttons(kwargs["reply_markup"])] == ["forget:yes", "forget:no"]


def test_forget_no_keeps_everything(tick_state, chat_history):
    bot = forget_tap(tick_state, "forget:no")

    assert bot.answers == [("cb1", None, False)]
    assert [text for text, _ in bot.edits] == [app.FORGET_CANCELLED]
    assert user_of(tick_state, CHAT) is not None
    assert rows(tick_state, "chat_turns", CHAT) == 2
    assert tick_state.forgotten == set()


@pytest.mark.parametrize("data", ["forget:maybe", "forget:", "forget:YES"])
def test_forget_tampered_data_is_answered_and_deletes_nothing(tick_state, chat_history, data):
    bot = forget_tap(tick_state, data)

    assert bot.answers == [("cb1", None, False)]
    assert bot.edits == []
    assert user_of(tick_state, CHAT) is not None
    assert tick_state.forgotten == set()


def test_forget_yes_deletes_the_chats_data_and_state(tick_state, chat_history):
    tick_state.seen[CHAT] = NOW
    tick_state.turned_away.add(CHAT)
    tick_state.chat_locks[CHAT] = asyncio.Lock()  # idle
    tick_state.chat_waiting[CHAT] = 0
    tick_state.pending[(DEC15, "ai")] = PendingTopic(chats={CHAT, 5}, failures=1)

    bot = forget_tap(tick_state, "forget:yes")

    assert user_of(tick_state, CHAT) is None
    assert rows(tick_state, "story_messages", CHAT) == 0 and rows(tick_state, "chat_turns", CHAT) == 0
    assert tick_state.forgotten == {CHAT}
    assert CHAT not in tick_state.seen and CHAT not in tick_state.turned_away
    assert CHAT not in tick_state.chat_locks and CHAT not in tick_state.chat_waiting
    assert tick_state.pending[(DEC15, "ai")].chats == {5}
    assert bot.answers == [("cb1", None, False)]
    assert [text for text, _ in bot.edits] == [app.FORGOTTEN]


def test_forget_yes_leaves_other_chats_alone(tick_state, chat_history):
    forget_tap(tick_state, "forget:yes")

    assert user_of(tick_state, 5) is not None
    assert rows(tick_state, "story_messages", 5) == 2 and rows(tick_state, "chat_turns", 5) == 2


def test_forget_yes_reply_to_an_old_story_message_is_not_a_story(tick_state, chat_history):
    forget_tap(tick_state, "forget:yes")

    assert pipeline.lookup_story(tick_state.db_path, CHAT, 77) is None


@pytest.mark.parametrize("busy", ["waiting", "locked", "sending"])
def test_forget_refused_while_the_chat_is_busy(tick_state, chat_history, busy):
    bot = StubBot()

    async def scenario():
        lock = asyncio.Lock()
        if busy == "waiting":
            tick_state.chat_waiting[CHAT] = 1
        elif busy == "locked":
            await lock.acquire()
            tick_state.chat_locks[CHAT] = lock
        else:
            tick_state.sending.add(CHAT)
        await app.forget_callback(make_callback(bot, "forget:yes"), make_context(bot, tick_state))

    run(scenario())

    assert bot.answers == [("cb1", app.FORGET_BUSY, True)]
    assert bot.edits == []
    assert user_of(tick_state, CHAT) is not None
    assert tick_state.forgotten == set()


def test_forget_edit_failure_is_only_logged(tick_state, chat_history, caplog):
    bot = StubBot(edit_error=BadRequest("Message to edit not found"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        forget_tap(tick_state, "forget:yes", bot)

    assert user_of(tick_state, CHAT) is None
    assert "could not edit the confirmation message" in caplog.text


def test_forgotten_chat_is_skipped_by_a_tick_that_read_it_before(tick_state, builds, monkeypatch):
    """The tick's user list was read before the delete: the chat is still skipped."""
    subscribe(tick_state, 1)
    subscribe(tick_state, 2)
    tick_state.forgotten.add(1)  # as if /forget ran after list_active_users

    bot = tick(tick_state, utc(2026, 12, 15, 7, 0))

    assert served(bot) == {2}


def test_forgotten_chat_comes_back_through_the_gate(tick_state):
    subscribe(tick_state, CHAT)
    forget_tap(tick_state, "forget:yes")
    bot = StubBot()

    assert passes(tick_state, make_update(bot, "/start", chat_id=CHAT), bot)

    assert user_of(tick_state, CHAT) is not None
    assert CHAT not in tick_state.forgotten
    assert tick_state.seen[CHAT] == NOW


def test_forgotten_chat_stays_forgotten_when_the_gate_refuses_it(tick_state):
    """Full bot: the chat can't register again, so it stays out of ticks."""
    tick_state.max_users = 0
    tick_state.forgotten.add(NEWCOMER)
    bot = StubBot()

    assert not passes(tick_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert NEWCOMER in tick_state.forgotten


def test_build_application_registers_the_m6_commands(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)
    commands = {
        name: h.callback for h in application.handlers[0] if isinstance(h, CommandHandler) for name in h.commands
    }

    assert commands["time"] is app.time_command
    assert commands["timezone"] is app.timezone_command
    assert commands["pause"] is app.pause_command
    assert commands["resume"] is app.resume_command
    assert commands["privacy"] is app.privacy_command
    assert commands["forget"] is app.forget_command


def test_build_application_forget_and_tz_buttons_do_not_reach_the_picker(tmp_path):
    application = build(tmp_path / "x.sqlite", with_jobs=False)
    picker = next(h for h in application.handlers[0] if isinstance(h, CallbackQueryHandler))
    bot = StubBot()

    assert not picker.check_update(make_callback(bot, "forget:yes"))
    assert not picker.check_update(make_callback(bot, "tz:Asia/Tokyo"))


# chat-history retention (from the ingest job)


@pytest.fixture
def ingest_ok(monkeypatch):
    monkeypatch.setattr(app.pipeline, "ingest_and_index", lambda *a: pipeline.IngestReport(0, 0, 0, 0))


@pytest.fixture
def prunes(monkeypatch):
    calls = []
    real = pipeline.prune_chat_history

    def spy(db_path, now, days):
        calls.append((now, days))
        return real(db_path, now, days)

    monkeypatch.setattr(app.pipeline, "prune_chat_history", spy)
    return calls


def test_ingest_job_prunes_at_most_once_per_server_day(tick_state, ingest_ok, prunes):
    context = make_context(StubBot(), tick_state)

    run(app.ingest_job(context))
    tick_state.clock.now = NOW + timedelta(hours=4)
    run(app.ingest_job(context))
    tick_state.clock.now = utc(2026, 12, 14, 23, 30)  # 00:30 Paris Tuesday: a new server day
    run(app.ingest_job(context))

    assert prunes == [(NOW, config.CHAT_TURN_RETENTION_DAYS), (utc(2026, 12, 14, 23, 30), config.CHAT_TURN_RETENTION_DAYS)]
    assert tick_state.pruned_on == DEC15


def test_ingest_job_prunes_even_after_a_failed_ingest(tick_state, prunes, monkeypatch):
    def boom(*args):
        raise OSError("feeds down")

    monkeypatch.setattr(app.pipeline, "ingest_and_index", boom)

    run(app.ingest_job(make_context(StubBot(), tick_state)))

    assert len(prunes) == 1


def test_prune_failure_is_logged_and_retried_next_run(tick_state, ingest_ok, monkeypatch, caplog):
    calls = []

    def flaky(*args):
        calls.append(args)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return (0, 0)

    monkeypatch.setattr(app.pipeline, "prune_chat_history", flaky)
    context = make_context(StubBot(), tick_state)

    with caplog.at_level(logging.ERROR, logger="briefly.bot.app"):
        run(app.ingest_job(context))
    assert tick_state.pruned_on is None
    run(app.ingest_job(context))

    assert len(calls) == 2
    assert tick_state.pruned_on == date(2026, 12, 14)
    assert "pruning the chat history failed" in caplog.text


def test_reply_to_a_pruned_story_message_is_not_a_story(tick_state, ingest_ok, seed_conn):
    seed_digest(seed_conn)
    story_id = pipeline.find_today_digest(tick_state.db_path, "ai", NOW, PARIS).stories[0].id
    old = NOW - timedelta(days=config.CHAT_TURN_RETENTION_DAYS + 1)
    pipeline.record_story_messages(tick_state.db_path, [(CHAT, 77, story_id)], old)
    run(app.ingest_job(make_context(StubBot(), tick_state)))
    bot = StubBot()

    run(app.text_message(make_update(bot, "why?", reply_to=77), make_context(bot, tick_state)))

    assert bot.texts() == [app.NOT_A_STORY]


def test_recent_story_message_survives_the_prune(tick_state, ingest_ok, seed_conn):
    seed_digest(seed_conn)
    story_id = pipeline.find_today_digest(tick_state.db_path, "ai", NOW, PARIS).stories[0].id
    recent = NOW - timedelta(days=config.CHAT_TURN_RETENTION_DAYS - 1)
    pipeline.record_story_messages(tick_state.db_path, [(CHAT, 77, story_id)], recent)

    run(app.ingest_job(make_context(StubBot(), tick_state)))

    assert pipeline.lookup_story(tick_state.db_path, CHAT, 77) is not None


# button taps the gate refuses are answered silently


def test_allowlist_gate_refused_tap_is_answered_silently(state, touches):
    bot = StubBot()

    assert not passes(state, make_callback(bot, "t:ai", chat_id=NEWCOMER), bot)

    assert bot.answers == [("cb1", None, False)]
    assert bot.sent == [] and touches == []


def test_allowlist_gate_refused_start_still_gets_the_chat_id(state):
    bot = StubBot()

    assert not passes(state, make_update(bot, "/start", chat_id=NEWCOMER), bot)

    assert bot.answers == []
    assert bot.texts() == [f"This is a private bot. Your chat id is {NEWCOMER}."]


def test_open_gate_turned_away_tap_is_answered_silently_without_db(open_state, touches):
    open_state.turned_away.add(NEWCOMER)
    bot = StubBot()

    assert not passes(open_state, make_callback(bot, "t:ai", chat_id=NEWCOMER), bot)

    assert bot.answers == [("cb1", None, False)]
    assert bot.sent == [] and touches == []


def test_open_gate_turned_away_message_gets_no_answer_call(open_state, touches):
    open_state.turned_away.add(NEWCOMER)
    bot = StubBot()

    assert not passes(open_state, make_update(bot, "hello", chat_id=NEWCOMER), bot)

    assert bot.answers == [] and bot.sent == []


def test_gate_silent_answer_failure_still_stops_the_update(state):
    bot = StubBot(answer_error=BadRequest("Query is too old"))

    assert not passes(state, make_callback(bot, "t:ai", chat_id=NEWCOMER), bot)


# help, welcome and menu texts


def test_help_lists_the_m6_commands(state):
    text = app.help_text(state)

    for command_name in ("/time", "/timezone", "/pause", "/resume", "/privacy", "/forget"):
        assert command_name in text
    assert "By default the digest arrives every day at 08:00 (Europe/Paris)" in text


def test_welcome_points_to_time_and_timezone():
    text = app.welcome_text()

    assert "/time" in text and "/timezone" in text


# post_init: the switch-day fix runs only on the start that adds last_digest_on


@pytest.fixture
def init_users_tz(monkeypatch):
    calls = []
    real = pipeline.init_users

    def spy(db_path, admin_ids, now, tz=None):
        calls.append(tz)
        return real(db_path, admin_ids, now, tz)

    monkeypatch.setattr(app.pipeline, "init_users", spy)
    return calls


def start(state):
    spy = ClientSpy()
    state.qdrant_factory = lambda: spy
    try:
        run(app.post_init(lifecycle_app(state, StubBot())))
    finally:
        spy.real.close()


def test_post_init_on_an_up_to_date_database_skips_the_switch_day_fix(state, init_users_tz):
    start(state)

    assert init_users_tz == [None]


def test_post_init_after_the_migration_marks_todays_recipients(state, init_users_tz, tmp_path):
    path = tmp_path / "old.sqlite"
    conn = db.connect(path)
    conn.executescript(db.SCHEMA.split("-- Milestone 6")[0])  # M5 tables
    conn.executescript(
        "CREATE TABLE users (chat_id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,"
        " topics TEXT, active INTEGER NOT NULL DEFAULT 1, is_admin INTEGER NOT NULL DEFAULT 0,"
        " digest_time TEXT, timezone TEXT);"
    )
    conn.commit()
    conn.close()
    state.db_path = path
    raw = db.connect(path)
    with raw:
        for chat in (1, 2):
            raw.execute("INSERT INTO users (chat_id, created_at, last_seen_at) VALUES (?, ?, ?)",
                        (chat, db.to_utc_iso(NOW), db.to_utc_iso(NOW)))
    seed_digest(raw, created_at=NOW - timedelta(hours=3))  # today's 08:00 digest (Paris)
    story_id = db.get_latest_digest(raw, "ai").stories[0].id
    with raw:
        db.save_story_message(raw, chat_id=1, message_id=10, story_id=story_id, sent_at=NOW - timedelta(hours=3))
    raw.close()

    start(state)
    second = list(init_users_tz)
    start(state)

    assert second == [PARIS]
    assert init_users_tz == [PARIS, None]  # one time only
    assert user_of(state, 1).last_digest_on == date(2026, 12, 14)
    assert user_of(state, 2).last_digest_on is None


# schedule_jobs: the tick


def test_schedule_jobs_runs_the_tick_every_quarter_hour_from_the_next_one(tmp_path):
    application = build(tmp_path / "x.sqlite", clock=lambda: utc(2026, 12, 15, 10, 7))

    job = next(j for j in application.job_queue.jobs() if j.name == "daily-digest")

    assert job.callback is app.digest_job
    assert job.job.trigger.interval == timedelta(minutes=config.DIGEST_TICK_MINUTES)
    assert job.job.trigger.start_date == utc(2026, 12, 15, 10, 15)



def test_schedule_jobs_runs_ingest_once_at_start_even_when_late_then_every_interval(tmp_path):
    # post_init (Qdrant + embedding model) can outlast INGEST_FIRST_DELAY_SECONDS
    # on a small VM: the start-up ingest must be a one-off job with no misfire
    # limit, so it runs late rather than being pushed a whole interval later.
    application = build(tmp_path / "x.sqlite")
    jobs = {j.name: j for j in application.job_queue.jobs()}

    start = jobs["ingest-on-start"]
    assert start.callback is app.ingest_job
    assert start.job.misfire_grace_time is None

    repeating = jobs["ingest"]
    assert repeating.callback is app.ingest_job
    assert repeating.job.trigger.interval == timedelta(hours=config.INGEST_EVERY_HOURS)


# --- per-user story count (/stories) -------------------------------------------------------


FIVE = tuple(((f"Outlet{k}", True),) for k in range(5))


@pytest.fixture
def builds5(monkeypatch):
    """Digest builds that save a five-story digest; ``calls`` lists the topics built."""
    ctl = SimpleNamespace(calls=[])

    def fake_build(db_path, qdrant, llm, topic, now, tz):
        ctl.calls.append(topic.key)
        conn = db.connect(db_path)
        try:
            seed_digest(conn, topic=topic.key, created_at=now, stories=FIVE)
        finally:
            conn.close()
        return pipeline.find_today_digest(db_path, topic.key, now, tz)

    monkeypatch.setattr(app.pipeline, "build_today_digest", fake_build)
    return ctl


def five_story_messages(state, seed_conn):
    """Today's seeded five-story AI digest as the messages send_topic gets."""
    seed_digest(seed_conn, stories=FIVE)
    digest = pipeline.find_today_digest(state.db_path, "ai", NOW, PARIS)
    return pipeline.load_digest_messages(state.db_path, digest, AI.label, NOW.astimezone(PARIS).date())


def headers_to(bot, chat_id):
    return [t for t in bot.texts(chat_id) if t.startswith("<b>AI &amp; Tech</b>")]


# parse_stories_callback / stories_keyboard


@pytest.mark.parametrize("data, expected", [("stories:3", 3), ("stories:5", 5)])
def test_parse_stories_callback_valid_choices(data, expected):
    assert app.parse_stories_callback(data) == expected


@pytest.mark.parametrize(
    "data", ["stories:4", "stories:5x", "stories: 5", "stories:05", "stories:", "tz:3", "3", "", None]
)
def test_parse_stories_callback_forged_or_unknown_is_none(data):
    assert app.parse_stories_callback(data) is None


def test_stories_keyboard_one_button_per_choice_current_ticked():
    markup = app.stories_keyboard(3)

    assert buttons(markup) == [("✅ 3 stories", "stories:3"), ("5 stories", "stories:5")]


# /stories and its buttons


def test_stories_command_ticks_the_default_for_a_new_user(tick_state):
    subscribe(tick_state, CHAT)

    bot = command(tick_state, "stories")

    (_, text, kwargs), = bot.sent
    assert "top 5 stories" in text
    assert buttons(kwargs["reply_markup"]) == [("3 stories", "stories:3"), ("✅ 5 stories", "stories:5")]


def test_stories_command_ticks_the_users_choice(tick_state):
    subscribe(tick_state, CHAT)
    pipeline.save_stories(tick_state.db_path, CHAT, 3, NOW)

    bot = command(tick_state, "stories")

    (_, text, kwargs), = bot.sent
    assert "top 3 stories" in text
    assert buttons(kwargs["reply_markup"])[0] == ("✅ 3 stories", "stories:3")


def test_stories_command_for_a_missing_user_registers_them(tick_state):
    bot = command(tick_state, "stories")

    assert user_of(tick_state, CHAT) is not None
    assert len(bot.sent) == 1


def test_stories_button_saves_answers_and_edits(tick_state):
    subscribe(tick_state, CHAT)
    bot = StubBot()

    run(app.stories_callback(make_callback(bot, "stories:3"), make_context(bot, tick_state)))

    assert user_of(tick_state, CHAT).stories == 3
    assert bot.answers == [("cb1", None, False)]
    assert len(bot.edits) == 1 and "top 3 stories" in bot.edits[0][0]
    assert bot.sent == []


@pytest.mark.parametrize("data", ["stories:4", "stories:5x", "stories:", "stories:-1"])
def test_stories_button_forged_is_answered_and_nothing_stored(tick_state, data):
    subscribe(tick_state, CHAT)
    bot = StubBot()

    run(app.stories_callback(make_callback(bot, data), make_context(bot, tick_state)))

    assert bot.answers == [("cb1", None, False)]
    assert bot.edits == [] and bot.sent == []
    assert user_of(tick_state, CHAT).stories is None


def test_stories_button_edit_failure_is_only_logged(tick_state, caplog):
    subscribe(tick_state, CHAT)
    bot = StubBot(edit_error=BadRequest("Message is not modified"))

    with caplog.at_level(logging.WARNING, logger="briefly.bot.app"):
        run(app.stories_callback(make_callback(bot, "stories:3"), make_context(bot, tick_state)))

    assert user_of(tick_state, CHAT).stories == 3
    assert "could not edit the confirmation message" in caplog.text


# send_topic with a stories map


def test_send_topic_trims_each_chat_to_its_count(state, seed_conn):
    messages = five_story_messages(state, seed_conn)
    bot = StubBot()

    result = run(app.send_topic(bot, state, AI, messages, [1, 2], stories={1: 3}))

    assert result == [1, 2]
    assert len(bot.texts(1)) == 4  # header + 3 stories
    assert len(story_message_ids(bot, 1, state.db_path)) == 3
    assert "Top 3 stories." in headers_to(bot, 1)[0]
    assert len(bot.texts(2)) == 6  # missing from the map: every story
    assert len(story_message_ids(bot, 2, state.db_path)) == 5
    assert "Top 5 stories." in headers_to(bot, 2)[0]


def test_send_topic_trimmed_chat_gets_the_best_ranked_stories(state, seed_conn):
    messages = five_story_messages(state, seed_conn)
    bot = StubBot()

    run(app.send_topic(bot, state, AI, messages, [1], stories={1: 3}))

    stories = [t for t in bot.texts(1) if not t.startswith("<b>AI &amp; Tech</b>")]
    assert [t.split("</b>")[0] for t in stories] == ["<b>1. Headline 1", "<b>2. Headline 2", "<b>3. Headline 3"]


def test_send_topic_records_story_messages_for_the_trimmed_chat_only(state, seed_conn):
    messages = five_story_messages(state, seed_conn)
    bot = StubBot()

    run(app.send_topic(bot, state, AI, messages, [1], stories={1: 3}))

    rows = seed_conn.execute("SELECT COUNT(*) FROM story_messages WHERE chat_id = 1").fetchone()[0]
    assert rows == 3


def test_send_topic_without_a_stories_map_sends_everything(state, seed_conn):
    messages = five_story_messages(state, seed_conn)
    bot = StubBot()

    run(app.send_topic(bot, state, AI, messages, [1]))

    assert len(story_message_ids(bot, 1, state.db_path)) == 5


# the tick and /digest honour the choice


def test_tick_sends_each_user_their_story_count(tick_state, builds5):
    subscribe(tick_state, 1)
    subscribe(tick_state, 2)
    pipeline.save_stories(tick_state.db_path, 1, 3, NOW)

    bot = tick(tick_state, utc(2026, 12, 15, 7, 0))

    assert len(story_message_ids(bot, 1, tick_state.db_path)) == 3
    assert "Top 3 stories." in headers_to(bot, 1)[0]
    assert len(story_message_ids(bot, 2, tick_state.db_path)) == 5
    assert "Top 5 stories." in headers_to(bot, 2)[0]
    assert builds5.calls == ["ai"]  # still built once for both


def test_digest_command_honours_the_users_story_count(tick_state, builds5):
    subscribe(tick_state, CHAT, "ai")
    pipeline.save_stories(tick_state.db_path, CHAT, 3, NOW)
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest"), make_context(bot, tick_state)))

    assert len(story_message_ids(bot, CHAT, tick_state.db_path)) == 3
    assert "Top 3 stories." in headers_to(bot, CHAT)[0]


def test_digest_command_with_a_topic_honours_the_users_story_count(tick_state, builds5):
    subscribe(tick_state, CHAT, "ai")
    pipeline.save_stories(tick_state.db_path, CHAT, 3, NOW)
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, tick_state, args=["ai"])))

    assert len(story_message_ids(bot, CHAT, tick_state.db_path)) == 3
    assert "Top 3 stories." in headers_to(bot, CHAT)[0]


def test_digest_command_default_user_gets_every_story(tick_state, builds5):
    subscribe(tick_state, CHAT, "ai")
    tick_state.clock.now = utc(2026, 12, 15, 6, 0)
    bot = StubBot()

    run(app.digest_command(make_update(bot, "/digest ai"), make_context(bot, tick_state, args=["ai"])))

    assert len(story_message_ids(bot, CHAT, tick_state.db_path)) == 5


# /stats, /help, /privacy


def stats_reply(state):
    bot = StubBot()
    run(app.stats_command(make_update(bot, "/stats", chat_id=ADMIN), make_context(bot, state)))
    (_, text, _), = bot.sent
    return text


def test_stats_shows_the_stories_per_topic_split(tick_state):
    for chat_id in (1, 2, 3):
        subscribe(tick_state, chat_id)
    pipeline.save_stories(tick_state.db_path, 1, 3, NOW)

    text = stats_reply(tick_state)

    users_line = next(line for line in text.splitlines() if line.startswith("<b>Users</b>"))
    assert users_line.endswith("; stories per topic: 3 for 1 user, 5 for 2 users")


def test_stats_without_users_omits_the_stories_suffix(tick_state):
    text = stats_reply(tick_state)

    assert "<b>Users</b>: 0" in text
    assert "stories per topic" not in text


def test_help_lists_stories(state):
    bot = StubBot()

    run(app.help_command(make_update(bot, "/help"), make_context(bot, state)))

    assert "/stories: how many stories per topic (3 or 5)" in bot.texts(CHAT)[0]


def test_privacy_mentions_the_stories_choice():
    assert "how many stories per topic" in app.privacy_text()


def test_public_commands_list_stories_after_topics():
    names = [c.command for c in app.PUBLIC_COMMANDS]

    assert names.index("stories") == names.index("topics") + 1


# the packaged catalog with the real config.DEFAULT_TOPICS


CATALOG_KEYS = ["ai", "science", "sports", "business", "world", "climate"]


@pytest.fixture
def catalog_state(open_state):
    """open_state with the packaged sources.yaml and the real DEFAULT_TOPICS."""
    open_state.topics = load_sources()
    open_state.default_topics = config.DEFAULT_TOPICS
    return open_state


def test_config_default_topics_are_the_original_three():
    assert config.DEFAULT_TOPICS == ("ai", "science", "sports")


def test_catalog_user_with_null_topics_gets_the_original_three(catalog_state):
    assert [t.key for t in catalog_state.user_topics(make_user(1, None))] == ["ai", "science", "sports"]


def test_catalog_no_user_gets_the_original_three(catalog_state):
    assert [t.key for t in catalog_state.user_topics(None)] == ["ai", "science", "sports"]


def test_catalog_user_can_choose_a_new_topic(catalog_state):
    assert [t.key for t in catalog_state.user_topics(make_user(1, ("climate", "ai")))] == ["ai", "climate"]


@pytest.mark.parametrize("stored", [("weather",), ("weather", "markets")])
def test_catalog_only_unknown_keys_fall_back_to_the_defaults(catalog_state, stored):
    assert [t.key for t in catalog_state.user_topics(make_user(1, stored))] == ["ai", "science", "sports"]


def test_catalog_unknown_key_is_dropped_and_known_ones_kept(catalog_state):
    topics = catalog_state.user_topics(make_user(1, ("weather", "world", "sports")))

    assert [t.key for t in topics] == ["sports", "world"]


def test_catalog_topics_picker_ticks_the_defaults_and_offers_every_topic(catalog_state):
    bot = StubBot()

    run(app.topics_command(make_update(bot, "/topics"), make_context(bot, catalog_state)))

    ((_, _, kwargs),) = bot.sent
    markup = kwargs["reply_markup"]
    assert [data for _, data in buttons(markup)] == [f"t:{key}" for key in CATALOG_KEYS] + ["t:done"]
    assert ticked(markup) == ["ai", "science", "sports"]


def test_catalog_picker_for_a_stored_unknown_key_ticks_the_defaults(catalog_state):
    pipeline.save_user_topics(catalog_state.db_path, CHAT, ["weather"], NOW)
    bot = StubBot()

    run(app.topics_command(make_update(bot, "/topics"), make_context(bot, catalog_state)))

    assert ticked(bot.sent[0][2]["reply_markup"]) == ["ai", "science", "sports"]
