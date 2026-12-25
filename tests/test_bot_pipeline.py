"""Tests for briefly.bot.pipeline: temp SQLite, FakeLLM, patched clustering, fake ingest/index."""
import sqlite3
import threading
from collections import Counter
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import pytest

from briefly import db
from briefly.bot import pipeline
from briefly.bot.format import format_digest_header
from briefly.bot.pipeline import LockedQdrant, OutgoingMessage
from briefly.digest.digest import fake_digest_llm
from briefly.llm.client import FakeLLM, LLMError
from bot_helpers import AI, NOW, SCIENCE, add_article, patch_clusters, seed_clusters, seed_digest

PARIS = ZoneInfo("Europe/Paris")


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "bot.sqlite"
    pipeline.init_database(path)
    return path


@pytest.fixture
def setup_conn(db_path):
    """A connection for seeding the database (the pipeline opens its own)."""
    conn = db.connect(db_path)
    yield conn
    conn.close()


# --- LockedQdrant ------------------------------------------------------------------


class SpyClient:
    def __init__(self, lock=None):
        self.lock = lock
        self.name = "spy"
        self.seen_locked = []
        self.entered = threading.Event()
        self.release = threading.Event()

    def search(self, x, *, k=1):
        self.seen_locked.append(self.lock.locked())
        return ("result", x, k)

    def fail(self):
        raise ValueError("boom")


def test_locked_qdrant_holds_lock_during_call():
    lock = threading.Lock()
    client = SpyClient(lock)

    result = LockedQdrant(client, lock).search(5, k=2)

    assert result == ("result", 5, 2)
    assert client.seen_locked == [True]
    assert not lock.locked()


def test_locked_qdrant_call_from_another_thread_waits_for_lock():
    lock = threading.Lock()
    proxy = LockedQdrant(SpyClient(lock), lock)
    done = threading.Event()

    def worker():
        proxy.search(1)
        done.set()

    with lock:
        thread = threading.Thread(target=worker)
        thread.start()
        assert not done.wait(timeout=0.2)  # blocked while the lock is held
    assert done.wait(timeout=5)
    thread.join(timeout=5)


def test_locked_qdrant_releases_lock_when_call_raises():
    lock = threading.Lock()

    with pytest.raises(ValueError, match="boom"):
        LockedQdrant(SpyClient(lock), lock).fail()
    assert not lock.locked()


def test_locked_qdrant_passes_non_callable_attributes_through():
    lock = threading.Lock()
    client = SpyClient(lock)

    assert LockedQdrant(client, lock).name == "spy"


def test_locked_qdrant_missing_attribute_raises_attribute_error():
    lock = threading.Lock()

    with pytest.raises(AttributeError):
        LockedQdrant(SpyClient(lock), lock).no_such_method


def test_locked_qdrant_works_with_real_in_memory_client(qdrant):
    from briefly import config
    from briefly.index import store

    proxy = LockedQdrant(qdrant, threading.Lock())
    store.ensure_collection(proxy)

    assert proxy.collection_exists(config.COLLECTION)


# --- ingest_and_index ------------------------------------------------------------------


def test_ingest_and_index_sums_stats_and_reports_indexed(db_path):
    seen = {}

    def fake_ingest(conn, topics):
        seen["ingest"] = (conn, topics)
        return {
            ("ai", "BBC"): Counter(new=2, duplicate=1, no_text=1),
            ("science", "Nature"): Counter(new=3, duplicate=4),
        }

    def fake_index(conn, qdrant):
        seen["index"] = (conn, qdrant)
        return 5

    report = pipeline.ingest_and_index(db_path, "QDRANT", [AI, SCIENCE], ingest=fake_ingest, index=fake_index)

    assert report == pipeline.IngestReport(new=5, duplicate=5, no_text=1, indexed=5)
    assert seen["ingest"][1] == [AI, SCIENCE]
    assert seen["index"] == (seen["ingest"][0], "QDRANT")  # same connection, the given Qdrant


def test_ingest_and_index_passes_none_for_all_topics(db_path):
    topics_seen = []

    pipeline.ingest_and_index(
        db_path, None, None, ingest=lambda conn, topics: topics_seen.append(topics) or {}, index=lambda c, q: 0
    )

    assert topics_seen == [None]


def test_ingest_and_index_empty_stats_are_zero(db_path):
    report = pipeline.ingest_and_index(db_path, None, ingest=lambda c, t: {}, index=lambda c, q: 0)

    assert report == pipeline.IngestReport(new=0, duplicate=0, no_text=0, indexed=0)


def test_ingest_and_index_closes_connection_and_propagates_errors(db_path):
    conns = []

    def failing_index(conn, qdrant):
        conns.append(conn)
        raise OSError("disk full")

    with pytest.raises(OSError):
        pipeline.ingest_and_index(db_path, None, ingest=lambda c, t: {}, index=failing_index)
    with pytest.raises(sqlite3.ProgrammingError):
        conns[0].execute("SELECT 1")


# --- find_today_digest / build_today_digest -------------------------------------------


def test_find_today_digest_none_before_any_build(db_path):
    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS) is None


def test_find_today_digest_finds_digest_of_the_local_day(db_path, setup_conn):
    digest_id = seed_digest(setup_conn, created_at=NOW.replace(hour=0, minute=30) - timedelta(hours=1))  # 00:30 Paris

    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS).id == digest_id


def test_find_today_digest_ignores_yesterdays(db_path, setup_conn):
    seed_digest(setup_conn, created_at=NOW - timedelta(days=1))

    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS) is None


def test_build_today_digest_builds_saves_and_returns(db_path, setup_conn, monkeypatch):
    seed_clusters(setup_conn, monkeypatch, n_stories=2)
    llm = fake_digest_llm()

    digest = pipeline.build_today_digest(db_path, None, llm, AI, NOW, PARIS)

    assert llm.call_count == 1
    assert isinstance(digest, db.StoredDigest)
    assert len(digest.stories) == 2
    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS).id == digest.id


def test_build_today_digest_reuses_saved_digest_without_llm_call(db_path, setup_conn, monkeypatch):
    seed_clusters(setup_conn, monkeypatch)
    llm = fake_digest_llm()

    first = pipeline.build_today_digest(db_path, None, llm, AI, NOW, PARIS)
    second = pipeline.build_today_digest(db_path, None, llm, AI, NOW + timedelta(hours=3), PARIS)

    assert llm.call_count == 1
    assert second.id == first.id


def test_build_today_digest_new_day_builds_again(db_path, setup_conn, monkeypatch):
    seed_clusters(setup_conn, monkeypatch)
    llm = fake_digest_llm()

    first = pipeline.build_today_digest(db_path, None, llm, AI, NOW, PARIS)
    second = pipeline.build_today_digest(db_path, None, llm, AI, NOW + timedelta(days=1), PARIS)

    assert llm.call_count == 2
    assert second.id != first.id


def test_build_today_digest_empty_topic_returns_none_without_llm_call(db_path, monkeypatch):
    cluster_calls = patch_clusters(monkeypatch, {})
    llm = FakeLLM()

    assert pipeline.build_today_digest(db_path, None, llm, AI, NOW, PARIS) is None
    assert llm.call_count == 0
    assert cluster_calls == ["ai"]
    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS) is None


def test_build_today_digest_llm_error_propagates_and_saves_nothing(db_path, setup_conn, monkeypatch):
    seed_clusters(setup_conn, monkeypatch)

    with pytest.raises(LLMError):
        pipeline.build_today_digest(db_path, None, FakeLLM([LLMError("quota")]), AI, NOW, PARIS)
    assert pipeline.find_today_digest(db_path, "ai", NOW, PARIS) is None


# --- digest_messages / load_digest_messages ---------------------------------------------


def test_digest_messages_none_is_a_single_empty_header():
    messages = pipeline.digest_messages(None, [], "Science", date(2026, 12, 14))

    assert len(messages) == 1
    assert messages[0].story_id is None
    assert "No stories" in messages[0].text


def test_digest_messages_header_then_one_message_per_story(db_path, setup_conn):
    seed_digest(setup_conn, stories=((("BBC", True),), (("Verge", True),)))
    digest = pipeline.find_today_digest(db_path, "ai", NOW, PARIS)
    articles = db.get_articles(setup_conn, [i for s in digest.stories for i in s.article_ids])

    messages = pipeline.digest_messages(digest, articles, "AI & Tech", date(2026, 12, 14))

    assert [m.story_id for m in messages] == [None] + [s.id for s in digest.stories]
    assert "Top 2 stories" in messages[0].text
    assert messages[1].text.startswith("<b>1. Headline 1</b>")
    assert messages[2].text.startswith("<b>2. Headline 2</b>")
    assert all(isinstance(m, OutgoingMessage) for m in messages)


def test_load_digest_messages_reads_article_rows_for_links(db_path, setup_conn):
    seed_digest(setup_conn, stories=((("BBC", True), ("Verge", False)),))
    digest = pipeline.find_today_digest(db_path, "ai", NOW, PARIS)

    messages = pipeline.load_digest_messages(db_path, digest, "AI", date(2026, 12, 14))

    assert ">BBC</a>" in messages[1].text
    assert ">Verge</a>" in messages[1].text
    assert messages[1].text.index(">BBC</a>") < messages[1].text.index(">Verge</a>")  # cited first


def test_load_digest_messages_none_does_not_need_the_database(tmp_path):
    missing = tmp_path / "nowhere" / "x.sqlite"

    messages = pipeline.load_digest_messages(missing, None, "AI", date(2026, 12, 14))

    assert len(messages) == 1
    assert not missing.exists()


# --- limit_stories ----------------------------------------------------------------------


DAY = date(2026, 12, 14)


def full_digest(n=5, label="AI & Tech", day=DAY):
    """A digest's messages as digest_messages builds them: a header, then ``n`` stories (ids 11..)."""
    header = OutgoingMessage(
        format_digest_header(label, day, n), header=pipeline.DigestHeader(label, day)
    )
    return [header] + [OutgoingMessage(f"story {k}", story_id=10 + k) for k in range(1, n + 1)]


def test_limit_stories_keeps_the_first_n_stories_in_order():
    limited = pipeline.limit_stories(full_digest(5), 3)

    assert [m.story_id for m in limited] == [None, 11, 12, 13]
    assert [m.text for m in limited[1:]] == ["story 1", "story 2", "story 3"]


def test_limit_stories_rebuilds_the_header_with_the_count_sent():
    limited = pipeline.limit_stories(full_digest(5), 3)

    assert "Top 3 stories." in limited[0].text
    assert "Top 5" not in limited[0].text
    assert limited[0].text == format_digest_header("AI & Tech", DAY, 3)
    assert limited[0].header == pipeline.DigestHeader("AI & Tech", DAY)


def test_limit_stories_header_keeps_its_own_day():
    """A previous day's digest (re-sent) keeps that day in its header, not today's."""
    yesterday = DAY - timedelta(days=1)

    limited = pipeline.limit_stories(full_digest(5, day=yesterday), 3)

    assert limited[0].text == format_digest_header("AI & Tech", yesterday, 3)
    assert "Sunday 13 December" in limited[0].text


def test_limit_stories_leaves_a_plain_header_alone():
    messages = [OutgoingMessage("plain header")] + full_digest(5)[1:]

    limited = pipeline.limit_stories(messages, 3)

    assert limited[0] == OutgoingMessage("plain header")
    assert len(limited) == 4


@pytest.mark.parametrize("n", [5, 6])
def test_limit_stories_n_at_or_above_total_is_unchanged(n):
    messages = full_digest(5)

    limited = pipeline.limit_stories(messages, n)

    assert limited == messages
    assert limited is not messages  # a new list: the shared digest is never mutated


def test_limit_stories_header_only_digest_is_unchanged():
    messages = pipeline.digest_messages(None, [], "Science", DAY)

    assert pipeline.limit_stories(messages, 3) == messages


def test_limit_stories_does_not_touch_the_input():
    messages = full_digest(5)
    before = list(messages)

    pipeline.limit_stories(messages, 3)

    assert messages == before


def test_limit_stories_on_a_real_digest(db_path, setup_conn):
    seed_digest(setup_conn, stories=tuple(((f"S{k}", True),) for k in range(5)))
    digest = pipeline.find_today_digest(db_path, "ai", NOW, PARIS)
    messages = pipeline.load_digest_messages(db_path, digest, "AI & Tech", DAY)

    limited = pipeline.limit_stories(messages, 3)

    assert [m.story_id for m in limited] == [None] + [s.id for s in digest.stories[:3]]
    assert "Top 3 stories." in limited[0].text
    assert limited[3].text.startswith("<b>3. Headline 3</b>")


# --- record_story_messages / lookup_story ---------------------------------------------


def test_record_then_lookup_story(db_path, setup_conn):
    seed_digest(setup_conn, stories=((("BBC", True),), (("Verge", True), ("Wired", False))))
    digest = pipeline.find_today_digest(db_path, "ai", NOW, PARIS)
    s1, s2 = digest.stories

    pipeline.record_story_messages(db_path, [(42, 100, s1.id), (42, 101, s2.id), (7, 100, s2.id)], NOW)

    assert pipeline.lookup_story(db_path, 42, 100).story.id == s1.id
    found = pipeline.lookup_story(db_path, 42, 101)
    assert found.story.article_ids == s2.article_ids
    assert found.story.cited_ids == s2.cited_ids
    assert found.topic == "ai"
    assert pipeline.lookup_story(db_path, 7, 100).story.id == s2.id


def test_record_story_messages_is_committed_for_other_connections(db_path, setup_conn):
    seed_digest(setup_conn)
    story_id = pipeline.find_today_digest(db_path, "ai", NOW, PARIS).stories[0].id

    pipeline.record_story_messages(db_path, [(1, 2, story_id)], NOW)

    assert setup_conn.execute("SELECT COUNT(*) FROM story_messages").fetchone()[0] == 1


def test_record_story_messages_is_all_or_nothing(db_path, setup_conn):
    seed_digest(setup_conn)
    story_id = pipeline.find_today_digest(db_path, "ai", NOW, PARIS).stories[0].id

    with pytest.raises(sqlite3.IntegrityError):
        pipeline.record_story_messages(db_path, [(1, 2, story_id), (1, 3, 99999)], NOW)
    assert pipeline.lookup_story(db_path, 1, 2) is None


def test_record_story_messages_empty_opens_nothing(tmp_path):
    missing = tmp_path / "nowhere" / "x.sqlite"

    pipeline.record_story_messages(missing, [], NOW)

    assert not missing.exists()


def test_lookup_story_unknown_message_is_none(db_path):
    assert pipeline.lookup_story(db_path, 42, 1) is None


# --- init_database / open_db --------------------------------------------------------


def test_init_database_adds_story_messages_to_pre_m4_database(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = db.connect(path)
    conn.executescript(db.SCHEMA.split("-- Milestone 4")[0])  # the M3 schema
    conn.commit()
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'story_messages'").fetchone() is None
    conn.close()

    pipeline.init_database(path)

    with pipeline.open_db(path) as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "story_messages" in names


def test_open_db_closes_connection_on_exit(db_path):
    with pipeline.open_db(db_path) as conn:
        add_article(conn, 1)

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


# --- answer_story_question / record_chat_exchange ---------------------------------------

from briefly.chat import answer as chat_answer  # noqa: E402
from briefly.llm.schemas import ChatAnswer  # noqa: E402


def mapped_story(db_path, setup_conn, message_id=77):
    seed_digest(setup_conn)
    story_id = pipeline.find_today_digest(db_path, "ai", NOW, PARIS).stories[0].id
    pipeline.record_story_messages(db_path, [(42, message_id, story_id)], NOW)
    return pipeline.lookup_story(db_path, 42, message_id)


def test_answer_story_question_opens_its_own_connection_and_answers(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    monkeypatch.setattr(chat_answer, "hybrid_search", lambda *a, **k: [])
    opened = []
    real_open = pipeline.open_db

    def spy_open(path):
        opened.append(path)
        return real_open(path)

    monkeypatch.setattr(pipeline, "open_db", spy_open)
    llm = FakeLLM([ChatAnswer(answer="Because.", cited_ids=list(sent.story.article_ids), used_background=False,
                              source="articles", needs_web_search=False, search_query="", web_cited=[])])

    reply = pipeline.answer_story_question(db_path, "QDRANT", llm, sent, "Why?", NOW)

    assert opened == [db_path]
    assert reply.answer == "Because."
    assert reply.cited_ids == sent.story.article_ids
    assert setup_conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_answer_story_question_works_from_a_worker_thread(db_path, setup_conn, monkeypatch):
    """The bot calls it through asyncio.to_thread: the connection must belong to that thread."""
    sent = mapped_story(db_path, setup_conn)
    monkeypatch.setattr(chat_answer, "hybrid_search", lambda *a, **k: [])
    llm = FakeLLM([ChatAnswer(answer="Ok.", cited_ids=[], used_background=False,
                              source="articles", needs_web_search=False, search_query="", web_cited=[])])
    result = {}

    worker = threading.Thread(
        target=lambda: result.update(reply=pipeline.answer_story_question(db_path, None, llm, sent, "Why?", NOW))
    )
    worker.start()
    worker.join(5)

    assert result["reply"].answer == "Ok."


def test_answer_story_question_llm_error_propagates(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    monkeypatch.setattr(chat_answer, "hybrid_search", lambda *a, **k: [])

    with pytest.raises(LLMError):
        pipeline.answer_story_question(db_path, None, FakeLLM([LLMError("x")]), sent, "Why?", NOW)


def record(db_path, story_id, **overrides):
    fields = dict(
        chat_id=42, story_id=story_id, question="Why?", question_message_id=501, answer="Because.",
        answer_message_ids=[1001, 1002], asked_at=NOW, answered_at=NOW + timedelta(seconds=3),
    )
    fields.update(overrides)
    pipeline.record_chat_exchange(db_path, **fields)


def test_record_chat_exchange_saves_both_turns(db_path, setup_conn):
    sent = mapped_story(db_path, setup_conn)

    record(db_path, sent.story.id)

    turns = db.get_chat_turns(setup_conn, 42, sent.story.id, 10)
    assert [(t.role, t.text, t.message_id) for t in turns] == [
        ("user", "Why?", 501), ("assistant", "Because.", 1001),
    ]
    assert turns[0].created_at == NOW
    assert turns[1].created_at == NOW + timedelta(seconds=3)


def test_record_chat_exchange_maps_every_answer_part_to_the_story(db_path, setup_conn):
    sent = mapped_story(db_path, setup_conn)

    record(db_path, sent.story.id)

    for message_id in (1001, 1002):
        assert pipeline.lookup_story(db_path, 42, message_id).story.id == sent.story.id


def test_record_chat_exchange_is_all_or_nothing(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    real_save = db.save_story_message

    def failing_save(conn, *, message_id, **kwargs):
        if message_id == 1002:
            raise sqlite3.OperationalError("disk I/O error")
        return real_save(conn, message_id=message_id, **kwargs)

    monkeypatch.setattr(pipeline.db, "save_story_message", failing_save)

    with pytest.raises(sqlite3.OperationalError):
        record(db_path, sent.story.id)

    assert setup_conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0
    assert pipeline.lookup_story(db_path, 42, 1001) is None


def test_record_chat_exchange_without_answer_messages_has_no_assistant_message_id(db_path, setup_conn):
    sent = mapped_story(db_path, setup_conn)

    record(db_path, sent.story.id, answer_message_ids=[])

    turns = db.get_chat_turns(setup_conn, 42, sent.story.id, 10)
    assert [t.message_id for t in turns] == [501, None]


def test_init_database_adds_chat_turns_to_older_database(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = db.connect(path)
    conn.executescript(db.SCHEMA.split("-- Milestone 4: the conversation")[0])  # the step-1 schema
    conn.commit()
    conn.close()

    pipeline.init_database(path)

    with pipeline.open_db(path) as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "chat_turns" in names


# --- lookup_followup_story -------------------------------------------------------------


def test_lookup_followup_story_within_window(db_path, setup_conn, monkeypatch):
    monkeypatch.setattr(pipeline.config, "CHAT_FOLLOWUP_WINDOW_MINUTES", 30)
    sent = mapped_story(db_path, setup_conn)
    record(db_path, sent.story.id, asked_at=NOW, answered_at=NOW)

    assert pipeline.lookup_followup_story(db_path, 42, NOW + timedelta(minutes=30)).story.id == sent.story.id
    assert pipeline.lookup_followup_story(db_path, 42, NOW + timedelta(minutes=31)) is None


def test_answer_story_question_passes_web_search_and_cap_through(db_path, setup_conn, monkeypatch):
    from briefly.web.search import DailyCap, WebResult

    sent = mapped_story(db_path, setup_conn)
    monkeypatch.setattr(chat_answer, "hybrid_search", lambda *a, **k: [])
    queries = []
    cap = DailyCap(5)

    def web_search(query):
        queries.append(query)
        return [WebResult(url="https://one.example/a", title="One", content="Snippet.")]

    llm = FakeLLM([
        ChatAnswer(answer="First.", cited_ids=[], used_background=False, source="articles",
                   needs_web_search=True, search_query="launch date", web_cited=[]),
        ChatAnswer(answer="From the web.", cited_ids=[], used_background=False, source="web",
                   needs_web_search=False, search_query="", web_cited=[1]),
    ])

    reply = pipeline.answer_story_question(db_path, None, llm, sent, "When?", NOW, web_search=web_search, web_cap=cap)

    assert queries == ["launch date"]
    assert cap.used(NOW) == 1
    assert reply.web_search == "used"
    assert reply.answer == "From the web."


def test_answer_story_question_web_search_off_by_default(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    monkeypatch.setattr(chat_answer, "hybrid_search", lambda *a, **k: [])
    llm = FakeLLM([ChatAnswer(answer="First.", cited_ids=[], used_background=False, source="articles",
                              needs_web_search=True, search_query="q", web_cited=[])])

    assert pipeline.answer_story_question(db_path, None, llm, sent, "When?", NOW).web_search == "disabled"


# --- users (M6) ----------------------------------------------------------------------


def user(db_path, chat_id):
    return pipeline.get_user(db_path, chat_id)


def test_touch_user_creates_a_new_user_under_the_cap(db_path):
    result = pipeline.touch_user(db_path, 1, NOW, max_users=2)

    assert result == pipeline.TouchResult("created", 1)
    assert user(db_path, 1).last_seen_at == NOW


def test_touch_user_without_cap_always_creates(db_path):
    for chat_id in (1, 2, 3):
        pipeline.touch_user(db_path, chat_id, NOW)

    assert pipeline.touch_user(db_path, 4, NOW, max_users=None).status == "created"


def test_touch_user_refuses_a_new_chat_at_the_cap_and_writes_nothing(db_path):
    pipeline.touch_user(db_path, 1, NOW, max_users=2)
    pipeline.touch_user(db_path, 2, NOW, max_users=2)

    result = pipeline.touch_user(db_path, 3, NOW, max_users=2)

    assert result == pipeline.TouchResult("full", 2)
    assert user(db_path, 3) is None


def test_touch_user_existing_user_passes_over_the_cap(db_path):
    """E.g. the cap was lowered: users already registered keep using the bot."""
    for chat_id in (1, 2, 3):
        pipeline.touch_user(db_path, chat_id, NOW)
    later = NOW + timedelta(hours=1)

    result = pipeline.touch_user(db_path, 2, later, max_users=1)

    assert result == pipeline.TouchResult("seen", 3)
    assert user(db_path, 2).last_seen_at == later


def test_touch_user_inactive_users_do_not_count_against_the_cap(db_path):
    """M6 step 3: a user who blocked the bot frees their slot."""
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.deactivate_user(db_path, 1)

    assert pipeline.touch_user(db_path, 2, NOW, max_users=1) == pipeline.TouchResult("created", 1)
    assert pipeline.touch_user(db_path, 3, NOW, max_users=1).status == "full"


def test_touch_user_reactivates_an_inactive_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.deactivate_user(db_path, 1)

    result = pipeline.touch_user(db_path, 1, NOW, max_users=1)

    assert result.status == "seen"
    assert user(db_path, 1).active is True


def test_touch_user_sets_the_admin_flag(db_path):
    pipeline.touch_user(db_path, 1, NOW, is_admin=True)

    assert user(db_path, 1).is_admin is True


def test_touch_user_commits(db_path, setup_conn):
    pipeline.touch_user(db_path, 1, NOW)

    assert db.get_user(setup_conn, 1) is not None


def test_get_user_unknown_is_none(db_path):
    assert pipeline.get_user(db_path, 999) is None


def test_list_active_users_skips_inactive(db_path):
    for chat_id in (1, 2, 3):
        pipeline.touch_user(db_path, chat_id, NOW)
    pipeline.deactivate_user(db_path, 2)

    assert [u.chat_id for u in pipeline.list_active_users(db_path)] == [1, 3]


def test_list_active_users_carries_topics(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.save_user_topics(db_path, 1, ["science"], NOW)

    (only,) = pipeline.list_active_users(db_path)
    assert only.topics == ("science",)


def test_save_user_topics_updates_an_existing_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    pipeline.save_user_topics(db_path, 1, ["ai", "science"], NOW + timedelta(hours=1))

    saved = user(db_path, 1)
    assert saved.topics == ("ai", "science")
    assert saved.last_seen_at == NOW  # not a visit: only the topics change


def test_save_user_topics_creates_a_missing_user(db_path):
    pipeline.save_user_topics(db_path, 5, ["ai"], NOW)

    saved = user(db_path, 5)
    assert saved.topics == ("ai",)
    assert saved.created_at == NOW


def test_deactivate_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    assert pipeline.deactivate_user(db_path, 1) is True

    assert user(db_path, 1).active is False


def test_deactivate_unknown_user_returns_false(db_path):
    assert pipeline.deactivate_user(db_path, 999) is False


def history_chat(setup_conn, chat_id, sent_at=NOW):
    """Record a story message in ``chat_id`` (M4-era history, before the users table)."""
    digest_id = seed_digest(setup_conn, created_at=sent_at)
    story_id = db.get_latest_digest(setup_conn, "ai").stories[0].id
    with setup_conn:
        db.save_story_message(setup_conn, chat_id=chat_id, message_id=digest_id, story_id=story_id, sent_at=sent_at)


def test_init_users_backfills_history_on_an_empty_table(db_path, setup_conn):
    earlier = NOW - timedelta(days=2)
    history_chat(setup_conn, 11, sent_at=earlier)

    seen = pipeline.init_users(db_path, [], NOW)

    assert seen == {11: earlier}
    assert user(db_path, 11).created_at == earlier


def test_init_users_syncs_admins_and_returns_them_as_seen(db_path):
    seen = pipeline.init_users(db_path, [7], NOW)

    assert seen == {7: NOW}
    assert user(db_path, 7).is_admin is True


def test_init_users_backfills_alongside_admins_on_first_start(db_path, setup_conn):
    """The admins created on the first start don't count as an existing table: the history is still read."""
    history_chat(setup_conn, 11)

    pipeline.init_users(db_path, [7], NOW)

    assert {u.chat_id for u in pipeline.list_active_users(db_path)} == {7, 11}


def test_init_users_does_not_backfill_once_users_exist(db_path, setup_conn):
    """A deleted user must not come back from old messages on the next start."""
    pipeline.touch_user(db_path, 1, NOW)
    history_chat(setup_conn, 11)

    seen = pipeline.init_users(db_path, [], NOW)

    assert user(db_path, 11) is None
    assert set(seen) == {1}


def test_init_users_second_start_does_not_backfill(db_path, setup_conn):
    pipeline.init_users(db_path, [7], NOW)
    history_chat(setup_conn, 11)

    pipeline.init_users(db_path, [7], NOW)

    assert user(db_path, 11) is None


def test_init_users_clears_removed_admins(db_path):
    pipeline.init_users(db_path, [7], NOW)

    pipeline.init_users(db_path, [8], NOW)

    assert user(db_path, 7).is_admin is False
    assert user(db_path, 8).is_admin is True


def test_init_users_leaves_inactive_users_out_of_seen(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.touch_user(db_path, 2, NOW - timedelta(hours=1))
    pipeline.deactivate_user(db_path, 1)

    assert pipeline.init_users(db_path, [], NOW) == {2: NOW - timedelta(hours=1)}


def test_init_users_commits(db_path, setup_conn):
    pipeline.init_users(db_path, [7], NOW)

    assert db.get_user(setup_conn, 7) is not None


# --- delivery settings, deliveries, privacy (M6 step 2) ------------------------------

TOKYO = ZoneInfo("Asia/Tokyo")


def test_save_digest_time_updates_and_returns_the_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    saved = pipeline.save_digest_time(db_path, 1, "07:30", NOW)

    assert saved.digest_time == "07:30"
    assert user(db_path, 1).digest_time == "07:30"


def test_save_digest_time_creates_a_missing_user(db_path):
    saved = pipeline.save_digest_time(db_path, 5, "06:15", NOW)

    assert saved.chat_id == 5 and saved.digest_time == "06:15"
    assert user(db_path, 5).last_seen_at == NOW


def test_save_timezone_updates_and_returns_the_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    saved = pipeline.save_timezone(db_path, 1, "Europe/London", NOW, PARIS)

    assert saved.timezone == "Europe/London"
    assert user(db_path, 1).timezone == "Europe/London"


def test_save_timezone_creates_a_missing_user(db_path):
    saved = pipeline.save_timezone(db_path, 5, "Asia/Tokyo", NOW, PARIS)

    assert saved.chat_id == 5 and saved.timezone == "Asia/Tokyo"


def test_save_timezone_moving_east_after_delivery_carries_the_day(db_path):
    """Delivered on Paris Dec 14; at 20:00 Paris it's Dec 15 in Tokyo: Dec 15 counts as delivered."""
    evening = NOW.replace(hour=19)  # 20:00 Paris, 04:00 Dec 15 in Tokyo
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.mark_delivered(db_path, [(1, date(2026, 12, 14))])

    saved = pipeline.save_timezone(db_path, 1, "Asia/Tokyo", evening, PARIS)

    assert saved.last_digest_on == date(2026, 12, 15)


def test_save_timezone_without_todays_delivery_carries_nothing(db_path):
    evening = NOW.replace(hour=19)
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.mark_delivered(db_path, [(1, date(2026, 12, 13))])

    assert pipeline.save_timezone(db_path, 1, "Asia/Tokyo", evening, PARIS).last_digest_on == date(2026, 12, 13)


def test_save_timezone_from_an_explicit_zone_uses_it_as_the_old_one(db_path):
    """Tokyo -> Paris at 04:00 JST Dec 15 (20:00 Paris Dec 14): moving west, nothing carried."""
    evening = NOW.replace(hour=19)
    pipeline.save_timezone(db_path, 1, "Asia/Tokyo", NOW, PARIS)
    pipeline.mark_delivered(db_path, [(1, date(2026, 12, 15))])

    saved = pipeline.save_timezone(db_path, 1, "Europe/Paris", evening, PARIS)

    assert saved.last_digest_on == date(2026, 12, 15)  # kept, never moved backwards


@pytest.mark.parametrize("paused", [True, False])
def test_save_paused(db_path, paused):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.save_paused(db_path, 1, not paused, NOW)

    assert pipeline.save_paused(db_path, 1, paused, NOW).paused is paused
    assert user(db_path, 1).paused is paused


def test_save_paused_creates_a_missing_user(db_path):
    assert pipeline.save_paused(db_path, 5, True, NOW).paused is True


@pytest.mark.parametrize("n", [3, 5])
def test_save_stories_updates_and_returns_the_user(db_path, n):
    pipeline.touch_user(db_path, 1, NOW)

    assert pipeline.save_stories(db_path, 1, n, NOW).stories == n
    assert user(db_path, 1).stories == n


def test_save_stories_creates_a_missing_user(db_path):
    assert pipeline.save_stories(db_path, 5, 3, NOW).stories == 3
    assert user(db_path, 5) is not None


def test_mark_delivered_records_and_commits(db_path, setup_conn):
    for chat_id in (1, 2):
        pipeline.touch_user(db_path, chat_id, NOW)

    pipeline.mark_delivered(db_path, [(1, date(2026, 12, 14)), (2, date(2026, 12, 15))])

    assert db.get_user(setup_conn, 1).last_digest_on == date(2026, 12, 14)
    assert db.get_user(setup_conn, 2).last_digest_on == date(2026, 12, 15)


def test_mark_delivered_empty_opens_no_database(tmp_path):
    missing = tmp_path / "nowhere" / "x.sqlite"

    pipeline.mark_delivered(missing, [])

    assert not missing.exists()


def test_forget_user_deletes_the_chats_rows_and_commits(db_path, setup_conn):
    sent = mapped_story(db_path, setup_conn)  # chat 42, message 77
    pipeline.touch_user(db_path, 42, NOW)
    record(db_path, sent.story.id)  # 2 turns, answer messages 1001 and 1002 mapped to the story

    deleted = pipeline.forget_user(db_path, 42)

    assert deleted == db.DeletedData(users=1, story_messages=3, chat_turns=2)
    assert db.get_user(setup_conn, 42) is None
    assert setup_conn.execute("SELECT COUNT(*) FROM story_messages WHERE chat_id = 42").fetchone()[0] == 0
    assert setup_conn.execute("SELECT COUNT(*) FROM chat_turns WHERE chat_id = 42").fetchone()[0] == 0


def test_prune_chat_history_uses_the_retention_days(db_path, setup_conn):
    seed_digest(setup_conn)
    story_id = db.get_latest_digest(setup_conn, "ai").stories[0].id
    pipeline.record_story_messages(db_path, [(1, 10, story_id)], NOW - timedelta(days=31))
    pipeline.record_story_messages(db_path, [(1, 11, story_id)], NOW - timedelta(days=29))

    assert pipeline.prune_chat_history(db_path, NOW, 30) == (0, 1)

    assert pipeline.lookup_story(db_path, 1, 10) is None
    assert pipeline.lookup_story(db_path, 1, 11) is not None


def test_chats_already_sent_finds_chats_with_any_of_the_stories(db_path, setup_conn):
    seed_digest(setup_conn, stories=((("BBC", True),), (("Verge", True),)))
    first, second = (s.id for s in db.get_latest_digest(setup_conn, "ai").stories)
    pipeline.record_story_messages(db_path, [(1, 10, first), (2, 11, second)], NOW)
    messages = [
        OutgoingMessage("header"),
        OutgoingMessage("story 1", story_id=first),
        OutgoingMessage("story 2", story_id=second),
    ]

    assert pipeline.chats_already_sent(db_path, messages) == {1, 2}


def test_chats_already_sent_header_only_digest_is_never_detected(tmp_path):
    """No story ids: nothing to look up (and the database isn't even opened)."""
    missing = tmp_path / "nowhere" / "x.sqlite"

    assert pipeline.chats_already_sent(missing, [OutgoingMessage("header")]) == set()
    assert not missing.exists()


def test_find_digest_for_day_finds_the_digest_of_that_local_day(db_path, setup_conn):
    digest_id = seed_digest(setup_conn, created_at=NOW - timedelta(days=1))

    found = pipeline.find_digest_for_day(db_path, "ai", date(2026, 12, 13), PARIS)

    assert found is not None and found.id == digest_id
    assert pipeline.find_digest_for_day(db_path, "ai", date(2026, 12, 14), PARIS) is None
    assert pipeline.find_digest_for_day(db_path, "science", date(2026, 12, 13), PARIS) is None


OLD_USERS = """
CREATE TABLE users (
    chat_id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, topics TEXT,
    active INTEGER NOT NULL DEFAULT 1, is_admin INTEGER NOT NULL DEFAULT 0, digest_time TEXT, timezone TEXT
);
"""


def old_database(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = db.connect(path)
    conn.executescript(OLD_USERS)
    conn.commit()
    conn.close()
    return path


def test_init_database_returns_the_added_columns(tmp_path):
    path = old_database(tmp_path)

    assert pipeline.init_database(path) == {"users": ["paused", "last_digest_on", "stories"]}
    assert pipeline.init_database(path) == {}


def test_init_database_fresh_database_adds_no_columns(tmp_path):
    assert pipeline.init_database(tmp_path / "fresh.sqlite") == {}


def test_init_users_with_tz_marks_chats_that_got_todays_digest(db_path, setup_conn):
    pipeline.touch_user(db_path, 1, NOW - timedelta(days=3))
    pipeline.touch_user(db_path, 2, NOW - timedelta(days=3))
    history_chat(setup_conn, 1, sent_at=NOW)

    pipeline.init_users(db_path, [], NOW, PARIS)

    assert user(db_path, 1).last_digest_on == date(2026, 12, 14)
    assert user(db_path, 2).last_digest_on is None


def test_init_users_without_tz_marks_nobody(db_path, setup_conn):
    pipeline.touch_user(db_path, 1, NOW - timedelta(days=3))
    history_chat(setup_conn, 1, sent_at=NOW)

    pipeline.init_users(db_path, [], NOW)

    assert user(db_path, 1).last_digest_on is None


def test_init_users_with_tz_marks_backfilled_chats_too(db_path, setup_conn):
    """First start: chats registered from today's history are marked in the same transaction."""
    history_chat(setup_conn, 11, sent_at=NOW)

    pipeline.init_users(db_path, [], NOW, PARIS)

    assert user(db_path, 11).last_digest_on == date(2026, 12, 14)


def test_touch_user_delivered_on_applies_to_a_new_user(db_path):
    pipeline.touch_user(db_path, 1, NOW, delivered_on=date(2026, 12, 14))

    assert user(db_path, 1).last_digest_on == date(2026, 12, 14)


def test_touch_user_delivered_on_is_ignored_for_an_existing_user(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    pipeline.touch_user(db_path, 1, NOW, delivered_on=date(2026, 12, 14))

    assert user(db_path, 1).last_digest_on is None


def test_touch_user_delivered_on_not_written_when_full(db_path):
    pipeline.touch_user(db_path, 1, NOW)

    result = pipeline.touch_user(db_path, 2, NOW, max_users=1, delivered_on=date(2026, 12, 14))

    assert result.status == "full"
    assert user(db_path, 2) is None


# --- fair use and admin stats (M6 step 3) ---------------------------------------------

from datetime import datetime, timezone  # noqa: E402


TODAY = date(2026, 12, 14)  # NOW's day in Paris


def usage_of(setup_conn, chat_id, day=TODAY):
    return db.get_usage(setup_conn, chat_id, day)


def test_read_usage_returns_the_chats_counters_and_the_days_totals(db_path, setup_conn):
    with setup_conn:
        db.add_usage(setup_conn, 1, TODAY, questions=2, web_searches=1, llm_calls=3)
        db.add_usage(setup_conn, 2, TODAY, questions=4, llm_calls=4)

    mine, everyone = pipeline.read_usage(db_path, 1, TODAY)

    assert mine == db.Usage(2, 1, 3)
    assert everyone == db.UsageTotals(users=2, questions=6, web_searches=1, llm_calls=7)


def test_read_usage_unknown_chat_and_empty_day_are_zeros(db_path):
    assert pipeline.read_usage(db_path, 1, TODAY) == (db.Usage(), db.UsageTotals())


def test_add_usage_commits_and_returns_the_updated_counters(db_path, setup_conn):
    pipeline.add_usage(db_path, 1, TODAY, questions=1, llm_calls=1)

    result = pipeline.add_usage(db_path, 1, TODAY, web_searches=1, llm_calls=1)

    assert result == db.Usage(questions=1, web_searches=1, llm_calls=2)
    assert usage_of(setup_conn, 1) == result


def test_reserve_question_counts_and_commits(db_path, setup_conn):
    assert pipeline.reserve_question(db_path, 1, TODAY, per_user=15, total=300) == ("ok", db.Usage(1, 0, 1))
    assert usage_of(setup_conn, 1) == db.Usage(1, 0, 1)


def test_reserve_question_passes_the_caps_through(db_path):
    pipeline.add_usage(db_path, 1, TODAY, questions=2)

    assert pipeline.reserve_question(db_path, 1, TODAY, per_user=2, total=None)[0] == "user-cap"
    assert pipeline.reserve_question(db_path, 3, TODAY, per_user=None, total=2)[0] == "global-cap"
    assert pipeline.reserve_question(db_path, 1, TODAY, per_user=None, total=None)[0] == "ok"


def test_prune_usage_uses_the_retention_days_and_today(db_path, setup_conn):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.add_usage(db_path, 1, TODAY - timedelta(days=31), questions=1)  # too old
    pipeline.add_usage(db_path, 1, TODAY - timedelta(days=30), questions=1)  # exactly at the cutoff: kept
    pipeline.add_usage(db_path, 9, TODAY - timedelta(days=1), questions=1)  # forgotten chat, past day
    pipeline.add_usage(db_path, 9, TODAY, questions=1)  # forgotten chat, today: kept

    assert pipeline.prune_usage(db_path, TODAY, 30) == 2

    rows = {(r["chat_id"], r["day"]) for r in setup_conn.execute("SELECT chat_id, day FROM usage")}
    assert rows == {(1, (TODAY - timedelta(days=30)).isoformat()), (9, TODAY.isoformat())}


def test_forget_user_with_today_keeps_todays_usage(db_path, setup_conn):
    pipeline.touch_user(db_path, 42, NOW)
    pipeline.add_usage(db_path, 42, TODAY - timedelta(days=1), questions=3)
    pipeline.add_usage(db_path, 42, TODAY, questions=5)

    deleted = pipeline.forget_user(db_path, 42, TODAY)

    assert deleted.users == 1 and deleted.usage == 1
    assert usage_of(setup_conn, 42) == db.Usage(questions=5)
    assert usage_of(setup_conn, 42, TODAY - timedelta(days=1)) == db.Usage()


def test_forget_user_without_today_deletes_all_usage(db_path, setup_conn):
    pipeline.add_usage(db_path, 42, TODAY, questions=5)

    assert pipeline.forget_user(db_path, 42).usage == 1
    assert usage_of(setup_conn, 42) == db.Usage()


def test_answer_story_question_passes_allow_web_through(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    seen = {}

    def fake_answer(conn, qdrant, llm, **kwargs):
        seen.update(kwargs)
        return "reply"

    monkeypatch.setattr(pipeline, "answer_question", fake_answer)

    assert pipeline.answer_story_question(db_path, None, FakeLLM(), sent, "Why?", NOW, allow_web=False) == "reply"
    assert seen["allow_web"] is False


def test_answer_story_question_allows_web_by_default(db_path, setup_conn, monkeypatch):
    sent = mapped_story(db_path, setup_conn)
    seen = {}
    monkeypatch.setattr(pipeline, "answer_question", lambda conn, q, llm, **kw: seen.update(kw))

    pipeline.answer_story_question(db_path, None, FakeLLM(), sent, "Why?", NOW)

    assert seen["allow_web"] is True


# touch_user: only active users count for the cap


def test_touch_user_returning_inactive_user_passes_when_full(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.deactivate_user(db_path, 1)
    pipeline.touch_user(db_path, 2, NOW, max_users=1)  # took the freed slot

    result = pipeline.touch_user(db_path, 1, NOW, max_users=1)

    assert result == pipeline.TouchResult("seen", 2)
    assert user(db_path, 1).active is True


def test_touch_user_result_counts_active_users_only(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.touch_user(db_path, 2, NOW)
    pipeline.deactivate_user(db_path, 1)

    assert pipeline.touch_user(db_path, 3, NOW, max_users=5) == pipeline.TouchResult("created", 2)


def test_touch_user_full_result_reports_active_users(db_path):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.touch_user(db_path, 2, NOW)
    pipeline.deactivate_user(db_path, 1)

    assert pipeline.touch_user(db_path, 3, NOW, max_users=1) == pipeline.TouchResult("full", 1)


# collect_stats


def test_collect_stats_gathers_the_days_numbers(db_path, setup_conn):
    pipeline.touch_user(db_path, 1, NOW)
    pipeline.touch_user(db_path, 2, NOW - timedelta(days=10))
    seed_digest(setup_conn, created_at=NOW)
    seed_digest(setup_conn, topic="science", created_at=NOW - timedelta(days=1))  # yesterday: not listed
    story_id = pipeline.find_today_digest(db_path, "ai", NOW, PARIS).stories[0].id
    pipeline.record_story_messages(db_path, [(1, 10, story_id), (2, 11, story_id)], NOW)
    pipeline.add_usage(db_path, 1, TODAY, questions=3, web_searches=1, llm_calls=4)
    pipeline.add_usage(db_path, 1, TODAY - timedelta(days=1), questions=9)

    stats = pipeline.collect_stats(db_path, TODAY, PARIS)

    assert stats.day == TODAY
    assert stats.users == db.UserStats(total=2, active=2, paused=0, new_today=1, seen_today=1)
    assert stats.usage == db.UsageTotals(users=1, questions=3, web_searches=1, llm_calls=4)
    assert [(d.topic, d.recipients) for d in stats.digests] == [("ai", 2)]
    assert isinstance(stats.digests, tuple)
    assert stats.articles.total == 4
    assert stats.articles.per_topic == {"ai": 2, "science": 2}


def test_collect_stats_uses_the_local_day_bounds(db_path, setup_conn):
    """23:30 UTC on Dec 13 is 00:30 on Dec 14 in Paris: that digest belongs to the 14th."""
    seed_digest(setup_conn, created_at=datetime(2026, 12, 13, 23, 30, tzinfo=timezone.utc))

    assert len(pipeline.collect_stats(db_path, TODAY, PARIS).digests) == 1
    assert pipeline.collect_stats(db_path, TODAY - timedelta(days=1), PARIS).digests == ()


def test_collect_stats_counts_stories_choices(db_path):
    for chat_id in (1, 2, 3):
        pipeline.touch_user(db_path, chat_id, NOW)
    pipeline.save_stories(db_path, 1, 3, NOW)

    stats = pipeline.collect_stats(db_path, TODAY, PARIS)

    assert stats.stories == ((3, 1), (5, 2))


def test_collect_stats_no_users_has_no_stories_choices(db_path):
    assert pipeline.collect_stats(db_path, TODAY, PARIS).stories == ()
