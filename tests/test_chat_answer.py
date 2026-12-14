"""Tests for briefly.chat.answer: article selection, background search and the one-call answer.

No network: the LLM is a FakeLLM, the archive search is either a recording
stand-in for ``hybrid_search`` or a real in-memory Qdrant with hand-built
vectors (the embedding models are replaced by fakes).
"""
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import models

from briefly import config, db
from briefly.chat import answer as chat
from briefly.index import store
from briefly.index.store import SearchHit
from briefly.llm.client import FakeLLM, LLMError
from briefly.llm.prompts import CHAT_SYSTEM
from briefly.llm.schemas import ChatAnswer
from bot_helpers import NOW, add_article, seed_digest

CHAT = 42


# --- helpers ---------------------------------------------------------------------------


def row(id, source, hours_ago=1):
    """A dict standing in for an article sqlite3.Row (what select_story_articles reads)."""
    return {"id": id, "source": source, "published_at": (NOW - timedelta(hours=hours_ago)).isoformat()}


def ids(rows):
    return [r["id"] for r in rows]


def sent_story(conn, *, stories=((("BBC", True), ("Verge", False)),), message_id=7):
    """Seed a digest, map ``message_id`` to its first story and return the SentStory."""
    seed_digest(conn, stories=stories)
    story_id = conn.execute("SELECT id FROM digest_stories ORDER BY id DESC LIMIT 1").fetchone()["id"]
    with conn:
        db.save_story_message(conn, chat_id=CHAT, message_id=message_id, story_id=story_id, sent_at=NOW)
    return db.get_story_for_message(conn, CHAT, message_id)


class SearchSpy:
    """Stands in for ``hybrid_search``: records its arguments, returns hits for ``ids`` (or raises)."""

    def __init__(self, ids=(), error=None):
        self.ids = list(ids)
        self.error = error
        self.calls = []

    def __call__(self, client, query, **kwargs):
        self.calls.append((client, query, kwargs))
        if self.error is not None:
            raise self.error
        return [SearchHit(id=i, score=1.0, topic="ai", source="X", published_at=NOW) for i in self.ids]


@pytest.fixture
def search(monkeypatch):
    spy = SearchSpy()
    monkeypatch.setattr(chat, "hybrid_search", spy)
    return spy


def reply(answer="The answer.", cited=(), used_background=False, *, source="articles",
          needs_web_search=False, search_query=""):
    return ChatAnswer(
        answer=answer, cited_ids=list(cited), used_background=used_background,
        source=source, needs_web_search=needs_web_search, search_query=search_query,
    )


def ask(conn, sent, llm, question="Why does it matter?", qdrant="QDRANT", now=NOW):
    return chat.answer_question(conn, qdrant, llm, chat_id=CHAT, story=sent, question=question, now=now)


# --- select_story_articles ----------------------------------------------------------------


def test_select_story_articles_cited_first_then_others():
    rows = [row(1, "A", 1), row(2, "B", 2), row(3, "C", 3)]

    assert ids(chat.select_story_articles(rows, cited_ids=[3])) == [3, 1, 2]


def test_select_story_articles_newest_first_within_each_group():
    rows = [row(1, "A", hours_ago=5), row(2, "B", hours_ago=1), row(3, "C", hours_ago=3), row(4, "D", hours_ago=9)]

    assert ids(chat.select_story_articles(rows, cited_ids=[3, 4])) == [3, 4, 2, 1]


def test_select_story_articles_one_per_outlet_before_a_second_one():
    rows = [row(1, "A", 1), row(2, "A", 2), row(3, "A", 3), row(4, "B", 4), row(5, "C", 5)]

    chosen = chat.select_story_articles(rows, cited_ids=[], limit=3)

    assert {r["source"] for r in chosen} == {"A", "B", "C"}
    assert ids(chosen) == [1, 4, 5]


def test_select_story_articles_fills_remaining_slots_with_second_articles():
    rows = [row(1, "A", 1), row(2, "A", 2), row(3, "A", 3), row(4, "B", 4)]

    assert ids(chat.select_story_articles(rows, cited_ids=[], limit=3)) == [1, 2, 4]


def test_select_story_articles_cited_article_wins_its_outlet_slot():
    rows = [row(1, "A", 1), row(2, "A", 9), row(3, "B", 2)]

    assert ids(chat.select_story_articles(rows, cited_ids=[2], limit=2)) == [2, 3]


def test_select_story_articles_default_cap_is_config():
    rows = [row(i, f"S{i}", i) for i in range(1, 20)]

    assert len(chat.select_story_articles(rows, cited_ids=[])) == config.CHAT_MAX_STORY_ARTICLES == 8


def test_select_story_articles_ignores_cited_ids_not_in_rows():
    assert ids(chat.select_story_articles([row(1, "A")], cited_ids=[99])) == [1]


def test_select_story_articles_empty():
    assert chat.select_story_articles([], cited_ids=[1]) == []


# --- find_background (hybrid_search stand-in) -------------------------------------------------


def test_find_background_query_and_filters(conn, search):
    sent = sent_story(conn)

    chat.find_background(conn, "QDRANT", sent, "What's next?", now=NOW)

    ((client, query, kwargs),) = search.calls
    assert client == "QDRANT"
    assert query == "Headline 1\nWhat's next?"
    assert kwargs["topic"] == "ai"
    assert kwargs["since"] == NOW - timedelta(days=config.ARTICLE_RETENTION_DAYS)
    assert list(kwargs["exclude_ids"]) == list(sent.story.article_ids)
    assert kwargs["limit"] == config.CHAT_BACKGROUND_ARTICLES
    assert kwargs["mode"] == "hybrid"
    assert kwargs["dense_score_threshold"] == config.CHAT_BACKGROUND_MIN_SIMILARITY


def test_find_background_passes_min_similarity(conn, search):
    sent = sent_story(conn)

    chat.find_background(conn, "Q", sent, "q", now=NOW, min_similarity=None)
    chat.find_background(conn, "Q", sent, "q", now=NOW, min_similarity=0.5)

    assert [kwargs["dense_score_threshold"] for _, _, kwargs in search.calls] == [None, 0.5]


def test_find_background_returns_rows_in_ranking_order_skipping_pruned(conn, search):
    sent = sent_story(conn)
    a = add_article(conn, 50, source="Wired")
    b = add_article(conn, 51, source="Ars")
    search.ids = [b, 9999, a]

    rows = chat.find_background(conn, "Q", sent, "q", now=NOW)

    assert ids(rows) == [b, a]


def test_find_background_zero_limit_skips_the_search(conn, search):
    sent = sent_story(conn)

    assert chat.find_background(conn, "Q", sent, "q", now=NOW, limit=0) == []
    assert search.calls == []


def test_find_background_search_error_gives_no_background_and_logs(conn, monkeypatch, caplog):
    sent = sent_story(conn)
    monkeypatch.setattr(chat, "hybrid_search", SearchSpy(error=RuntimeError("qdrant folder locked")))

    with caplog.at_level(logging.ERROR, logger="briefly.chat.answer"):
        assert chat.find_background(conn, "Q", sent, "q", now=NOW) == []
    assert "background search failed" in caplog.text
    assert caplog.records[0].exc_info[0] is RuntimeError


# --- find_background against a real in-memory Qdrant -----------------------------------------


def unit(i):
    vec = np.zeros(config.DENSE_DIM, dtype=np.float32)
    vec[i] = 1.0
    return vec


class QueryDense:
    """Fake dense model: every query gets the same vector (component 0)."""

    def query_embed(self, query):
        yield unit(0)


class QuerySparse:
    def query_embed(self, query):
        yield type("S", (), {"indices": np.array([1], dtype=np.int64), "values": np.ones(1, dtype=np.float32)})()


def put(client, point_id, vector, *, topic="ai", published_at=NOW, sparse=True):
    store.ensure_collection(client)
    client.upsert(config.COLLECTION, points=[models.PointStruct(
        id=point_id,
        vector={store.DENSE_VECTOR: np.asarray(vector).tolist(),
                store.SPARSE_VECTOR: models.SparseVector(indices=[1] if sparse else [2], values=[1.0])},
        payload={"topic": topic, "source": "X", "published_at": published_at.timestamp()},
    )])


def test_find_background_real_qdrant_filters_topic_window_story_and_floor(conn, qdrant, monkeypatch):
    monkeypatch.setattr(store, "dense_model", QueryDense)
    monkeypatch.setattr(store, "sparse_model", QuerySparse)
    sent = sent_story(conn)
    related = add_article(conn, 60, source="Wired")
    unrelated = add_article(conn, 61, source="Ars")  # shares the keyword but not the meaning
    other_topic = add_article(conn, 62, source="Nature", topic="science")
    too_old = add_article(conn, 63, source="Old")
    put(qdrant, related, unit(0) + 0.2 * unit(1))  # cosine ~0.98
    put(qdrant, unrelated, unit(1))  # cosine 0
    put(qdrant, other_topic, unit(0), topic="science")
    put(qdrant, too_old, unit(0), published_at=NOW - timedelta(days=config.ARTICLE_RETENTION_DAYS + 1))
    for article_id in sent.story.article_ids:  # the story's own articles match best
        put(qdrant, article_id, unit(0))

    rows = chat.find_background(conn, qdrant, sent, "Why?", now=NOW)

    assert ids(rows) == [related]


# --- answer_question ----------------------------------------------------------------------------


def test_answer_question_makes_one_llm_call_with_chat_system_and_schema(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply()])

    result = ask(conn, sent, llm)

    assert llm.call_count == 1
    (call,) = llm.calls
    assert call.schema is ChatAnswer
    assert call.system == CHAT_SYSTEM
    assert result.answer == "The answer."
    assert result.model == "fake"


def test_answer_question_prompt_holds_story_articles_date_and_stripped_question(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply()])

    result = ask(conn, sent, llm, question="  Why does it matter?  ")

    prompt = llm.calls[0].prompt
    for article_id in sent.story.article_ids:
        assert f'<article id="{article_id}"' in prompt
    assert "Date: 2026-12-14 10:00 UTC" in prompt
    assert prompt.endswith("<question>Why does it matter?</question>\n")
    assert "<background>(none found)</background>" in prompt
    assert result.prompt_chars == len(prompt)


def test_answer_question_cites_only_ids_in_the_prompt(conn, search, caplog):
    sent = sent_story(conn)
    bbc, verge = sent.story.article_ids
    llm = FakeLLM([reply(cited=[verge, 4242, bbc, verge])])

    with caplog.at_level(logging.WARNING, logger="briefly.chat.answer"):
        result = ask(conn, sent, llm)

    assert result.cited_ids == (verge, bbc)  # hallucinated id dropped, duplicates removed, order kept
    assert ids(result.cited_articles) == [verge, bbc]
    assert "4242" in caplog.text


def test_answer_question_drops_cited_id_of_a_real_article_not_in_the_prompt(conn, search):
    sent = sent_story(conn)
    outside = add_article(conn, 70, source="Elsewhere")
    llm = FakeLLM([reply(cited=[outside])])

    result = ask(conn, sent, llm)

    assert result.cited_ids == ()
    assert result.cited_articles == ()


def test_answer_question_background_in_prompt_and_citable(conn, search):
    sent = sent_story(conn)
    bg = add_article(conn, 80, source="Wired")
    search.ids = [bg]
    llm = FakeLLM([reply(cited=[bg])])

    result = ask(conn, sent, llm)

    background_block = llm.calls[0].prompt.split("<background>", 1)[1].split("</background>", 1)[0]
    assert f'<article id="{bg}"' in background_block
    assert result.background_ids == (bg,)
    assert result.cited_ids == (bg,)
    assert result.used_background is True


@pytest.mark.parametrize(
    "background, cite_background, flag, expected",
    [
        (True, True, False, True),  # cited background wins over a forgotten flag
        (True, False, True, True),  # the model says it used it
        (True, False, False, False),
        (False, False, True, False),  # flag without any background in the prompt
    ],
)
def test_answer_question_used_background_derived(conn, search, background, cite_background, flag, expected):
    sent = sent_story(conn)
    bg = add_article(conn, 80, source="Wired")
    search.ids = [bg] if background else []
    llm = FakeLLM([reply(cited=[bg] if cite_background else [], used_background=flag)])

    assert ask(conn, sent, llm).used_background is expected


def test_answer_question_truncates_long_answer(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(answer="word " * 2000)])

    result = ask(conn, sent, llm)

    assert len(result.answer) <= config.CHAT_MAX_ANSWER_CHARS
    assert result.answer.endswith("…")


@pytest.mark.parametrize("answer", ["", "   \n  "])
def test_answer_question_empty_answer_raises_llm_error(conn, search, answer):
    sent = sent_story(conn)

    with pytest.raises(LLMError, match="empty answer"):
        ask(conn, sent, FakeLLM([reply(answer=answer)]))


def test_answer_question_llm_error_propagates(conn, search):
    sent = sent_story(conn)

    with pytest.raises(LLMError, match="down"):
        ask(conn, sent, FakeLLM([LLMError("down")]))


def test_answer_question_without_cluster_articles_falls_back_to_summary(conn, search, caplog):
    sent = sent_story(conn)
    with conn:  # pruned from SQLite after the story was looked up
        conn.executemany("DELETE FROM articles WHERE id = ?", [(i,) for i in sent.story.article_ids])
    llm = FakeLLM([reply(cited=list(sent.story.article_ids))])

    with caplog.at_level(logging.WARNING, logger="briefly.chat.answer"):
        result = ask(conn, sent, llm)

    prompt = llm.calls[0].prompt
    assert "Summary: Summary 1." in prompt
    assert "<article" not in prompt
    assert result.cited_ids == ()
    assert "answering from the summary" in caplog.text


def test_answer_question_includes_history_of_this_chat_and_story(conn, search):
    sent = sent_story(conn)
    with conn:
        db.add_chat_turn(conn, chat_id=CHAT, story_id=sent.story.id, role="user", text="Who built it?",
                         created_at=NOW)
        db.add_chat_turn(conn, chat_id=CHAT, story_id=sent.story.id, role="assistant", text="NASA did.",
                         created_at=NOW)
        db.add_chat_turn(conn, chat_id=CHAT + 1, story_id=sent.story.id, role="user", text="other chat",
                         created_at=NOW)
    llm = FakeLLM([reply()])

    ask(conn, sent, llm, question="And the cost?")

    prompt = llm.calls[0].prompt
    assert '<turn role="user">Who built it?</turn>\n<turn role="assistant">NASA did.</turn>' in prompt
    assert "other chat" not in prompt
    assert prompt.index("<conversation>") < prompt.index("<question>And the cost?")


def test_answer_question_history_limited_to_config_turns(conn, search, monkeypatch):
    monkeypatch.setattr(config, "CHAT_HISTORY_TURNS", 2)
    sent = sent_story(conn)
    with conn:
        for i in range(4):
            db.add_chat_turn(conn, chat_id=CHAT, story_id=sent.story.id, role="user", text=f"turn{i}",
                             created_at=NOW)
    llm = FakeLLM([reply()])

    ask(conn, sent, llm)

    prompt = llm.calls[0].prompt
    assert "turn2" in prompt and "turn3" in prompt
    assert "turn0" not in prompt and "turn1" not in prompt


def test_answer_question_saves_nothing(conn, search):
    sent = sent_story(conn)

    ask(conn, sent, FakeLLM([reply()]))

    assert conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_answer_question_search_failure_still_answers(conn, monkeypatch):
    sent = sent_story(conn)
    monkeypatch.setattr(chat, "hybrid_search", SearchSpy(error=RuntimeError("boom")))

    result = ask(conn, sent, FakeLLM([reply()]))

    assert result.answer == "The answer."
    assert result.background_ids == ()


def test_answer_question_rejects_naive_now(conn, search):
    sent = sent_story(conn)

    with pytest.raises(ValueError, match="timezone-aware"):
        ask(conn, sent, FakeLLM([reply()]), now=datetime(2026, 12, 14, 10))


def test_answer_question_background_window_uses_now(conn, search):
    sent = sent_story(conn)
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)

    ask(conn, sent, FakeLLM([reply()]), now=now)

    assert search.calls[0][2]["since"] == now - timedelta(days=config.ARTICLE_RETENTION_DAYS)


# --- ChatAnswer schema: provenance fields -----------------------------------------------

VALID_ANSWER = dict(
    answer="A.", cited_ids=[], used_background=False, source="articles", needs_web_search=False, search_query="",
)


@pytest.mark.parametrize("field", ["source", "needs_web_search", "search_query"])
def test_chat_answer_provenance_field_is_required(field):
    """No defaults on purpose: a reply that omits them must fail validation, not pass as "articles"."""
    data = {k: v for k, v in VALID_ANSWER.items() if k != field}

    with pytest.raises(ValidationError) as excinfo:
        ChatAnswer.model_validate(data)

    assert field in str(excinfo.value)


@pytest.mark.parametrize("value", ["web", "Articles", "", "both"])
def test_chat_answer_rejects_unknown_source(value):
    with pytest.raises(ValidationError):
        ChatAnswer.model_validate({**VALID_ANSWER, "source": value})


@pytest.mark.parametrize("value", ["articles", "general", "mixed"])
def test_chat_answer_accepts_each_source(value):
    assert ChatAnswer.model_validate({**VALID_ANSWER, "source": value}).source == value


# --- reconcile_source -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, cited, expected",
    [
        ("general", [3], "mixed"),  # general + valid citations is a contradiction: citations win
        ("general", [], "general"),
        ("articles", [], "articles"),  # "the articles don't say" is still about the articles
        ("articles", [3, 4], "articles"),
        ("mixed", [], "mixed"),
        ("mixed", [3], "mixed"),
    ],
)
def test_reconcile_source(source, cited, expected):
    assert chat.reconcile_source(source, cited, story_id=1) == expected


# --- answer_question: provenance -------------------------------------------------------------


@pytest.mark.parametrize("source", ["articles", "general", "mixed"])
def test_answer_question_passes_source_through(conn, search, source):
    sent = sent_story(conn)
    cited = [sent.story.article_ids[0]] if source != "general" else []

    result = ask(conn, sent, FakeLLM([reply(cited=cited, source=source)]))

    assert result.source == source


def test_answer_question_general_with_valid_citation_becomes_mixed(conn, search):
    sent = sent_story(conn)

    result = ask(conn, sent, FakeLLM([reply(cited=[sent.story.article_ids[0]], source="general")]))

    assert result.source == "mixed"


def test_answer_question_general_with_only_invented_ids_stays_general(conn, search):
    """Invented ids are dropped before reconciling, so they can't turn "general" into "mixed"."""
    sent = sent_story(conn)

    result = ask(conn, sent, FakeLLM([reply(cited=[4242], source="general")]))

    assert result.cited_ids == ()
    assert result.source == "general"


def test_answer_question_articles_without_citations_stays_articles(conn, search):
    sent = sent_story(conn)

    result = ask(conn, sent, FakeLLM([reply(cited=[], source="articles")]))

    assert result.source == "articles"


def test_answer_question_keeps_search_query_when_web_search_needed(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(needs_web_search=True, search_query="  nasa artemis latest news  ")])

    result = ask(conn, sent, llm)

    assert result.needs_web_search is True
    assert result.search_query == "nasa artemis latest news"


def test_answer_question_blanks_search_query_when_web_search_not_needed(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(needs_web_search=False, search_query="stray query the model left in")])

    result = ask(conn, sent, llm)

    assert result.needs_web_search is False
    assert result.search_query == ""


def test_answer_question_log_has_provenance_but_not_question_or_query(conn, search, caplog):
    sent = sent_story(conn)
    llm = FakeLLM([reply(source="general", needs_web_search=True, search_query="zqxsearchmarker")])

    with caplog.at_level(logging.DEBUG, logger="briefly.chat.answer"):
        ask(conn, sent, llm, question="What about zqxquestionmarker?")

    (line,) = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and "answered" in r.getMessage()]
    assert "source=general" in line
    assert "needs_web_search=True" in line
    assert "zqxquestionmarker" not in caplog.text
    assert "zqxsearchmarker" not in caplog.text
