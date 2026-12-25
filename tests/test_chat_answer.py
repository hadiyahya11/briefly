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
        source=source, needs_web_search=needs_web_search, search_query=search_query, web_cited=[],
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
    answer="A.", cited_ids=[], used_background=False, source="articles", needs_web_search=False, search_query="", web_cited=[],
)


@pytest.mark.parametrize("field", ["source", "needs_web_search", "search_query"])
def test_chat_answer_provenance_field_is_required(field):
    """No defaults on purpose: a reply that omits them must fail validation, not pass as "articles"."""
    data = {k: v for k, v in VALID_ANSWER.items() if k != field}

    with pytest.raises(ValidationError) as excinfo:
        ChatAnswer.model_validate(data)

    assert field in str(excinfo.value)


@pytest.mark.parametrize("value", ["Articles", "", "both"])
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


# --- web search: two-stage answers (M5 step 4) ---------------------------------------------

from briefly.web.search import DailyCap, WebResult, WebSearchError  # noqa: E402

R1 = WebResult(url="https://one.example/a", title="One", content="First snippet.")
R2 = WebResult(url="https://two.example/b", title="Two", content="Second snippet.")
R3 = WebResult(url="https://three.example/c", title="Three", content="Third snippet.")


def web_reply(answer="Web answer.", cited=(), *, source="web", web_cited=(), needs_web_search=False,
              search_query=""):
    return ChatAnswer(
        answer=answer, cited_ids=list(cited), used_background=False, source=source,
        needs_web_search=needs_web_search, search_query=search_query, web_cited=list(web_cited),
    )


def flag_reply(answer="First answer.", search_query="artemis launch date", **kwargs):
    """A stage-1 answer that asks for a web search."""
    return reply(answer, needs_web_search=True, search_query=search_query, **kwargs)


class FakeSearch:
    """Stands in for the web search: records queries, returns ``results`` or raises ``error``."""

    def __init__(self, results=(R1, R2), error=None):
        self.results = list(results)
        self.error = error
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.results


class Ticks:
    """An injectable monotonic clock returning the given values in turn (then the last one)."""

    def __init__(self, *values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]


def ask_web(conn, sent, llm, web_search=None, *, question="Why does it matter?", **kwargs):
    kwargs.setdefault("clock", Ticks(0.0))
    return chat.answer_question(
        conn, "QDRANT", llm, chat_id=CHAT, story=sent, question=question, now=NOW, web_search=web_search, **kwargs,
    )


# --- trigger matrix ---


def test_web_flag_triggers_search_and_second_call(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, web)

    assert web.queries == ["artemis launch date"]
    assert llm.call_count == 2
    assert result.web_trigger == "flag"
    assert result.web_search == "used"
    assert result.answer == "Web answer."


def test_web_general_source_triggers_search(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(source="general", search_query="terminal-bench"), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, web)

    assert web.queries == ["terminal-bench"]
    assert result.web_trigger == "general"
    assert result.web_search == "used"


def test_web_mixed_source_triggers_search(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(cited=[sent.story.article_ids[0]], source="mixed", search_query="q"), web_reply()])

    result = ask_web(conn, sent, llm, web)

    assert result.web_trigger == "general"
    assert len(web.queries) == 1


def test_web_general_with_valid_citation_reconciled_to_mixed_triggers_search(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(cited=[sent.story.article_ids[0]], source="general"), web_reply()])

    assert ask_web(conn, sent, llm, web).web_trigger == "general"


def test_web_stage1_web_source_without_citation_counts_as_general(conn, search):
    """A first answer can't use the web: "web" there is reconciled to "general", which triggers a search."""
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(source="web"), web_reply()])

    assert ask_web(conn, sent, llm, web).web_trigger == "general"


def test_web_articles_source_never_searches(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(cited=[sent.story.article_ids[0]], source="articles", search_query="stray")])

    result = ask_web(conn, sent, llm, web)

    assert web.queries == []
    assert llm.call_count == 1
    assert result.web_trigger == "none"
    assert result.web_search == "not-needed"
    assert result.search_query == ""


@pytest.mark.parametrize("source", ["general", "mixed"])
def test_web_search_on_general_off_does_not_search_general_answers(conn, search, source):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(source=source, search_query="q")])

    result = ask_web(conn, sent, llm, web, search_on_general=False)

    assert web.queries == []
    assert result.web_trigger == "none"
    assert result.web_search == "not-needed"


def test_web_search_on_general_off_still_honours_the_flag(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(source="general"), web_reply()])

    assert ask_web(conn, sent, llm, web, search_on_general=False).web_trigger == "flag"


def test_web_flag_wins_over_general_trigger(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(source="general"), web_reply()])

    assert ask_web(conn, sent, llm, FakeSearch()).web_trigger == "flag"


# --- query ---


def test_web_query_is_cleaned_model_query(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(search_query="  artemis \n launch   date "), web_reply()])

    result = ask_web(conn, sent, llm, web)

    assert web.queries == ["artemis launch date"]
    assert result.search_query == "artemis launch date"


def test_web_query_is_capped(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(search_query="word " * 100), web_reply()])

    ask_web(conn, sent, llm, web)

    assert len(web.queries[0]) <= config.WEB_SEARCH_MAX_QUERY_CHARS


@pytest.mark.parametrize("model_query", ["", "   "])
def test_web_query_falls_back_to_headline_and_short_question(conn, search, model_query):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(search_query=model_query), web_reply()])

    result = ask_web(conn, sent, llm, web, question="  Who is he?  ")

    assert web.queries == ["Headline 1 Who is he?"]
    assert result.search_query == "Headline 1 Who is he?"


# --- fallback_query ---


def question_of(words, chars):
    """A question with exactly ``words`` words and ``chars`` characters."""
    head = " ".join(["a"] * (words - 1)) + " "
    return head + "b" * (chars - len(head))


@pytest.mark.parametrize(
    "words, chars, headline_first",
    [
        (7, 59, True),
        (7, 60, True),  # under 8 words: short even when long in characters
        (7, 120, True),
        (8, 59, True),  # under 60 characters: short even with 8 words
        (8, 60, False),  # both boundaries reached: self-contained, no headline
        (12, 100, False),
    ],
)
def test_fallback_query_boundaries(words, chars, headline_first):
    question = question_of(words, chars)
    assert (len(question.split()), len(question)) == (words, chars)

    expected = f"Headline {question}" if headline_first else question
    assert chat.fallback_query("Headline", question) == expected


def test_fallback_query_strips_both():
    assert chat.fallback_query("  H  ", "  why?  ") == "H why?"


def test_fallback_query_empty_question_is_headline():
    assert chat.fallback_query("H", "") == "H"


# --- statuses ---


def test_web_disabled_without_search_function(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, None)

    assert result.web_search == "disabled"
    assert llm.call_count == 1
    assert result.answer == "First answer."
    assert result.web_search_unavailable is True


def test_web_capped_skips_search(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, web, web_cap=DailyCap(0))

    assert result.web_search == "capped"
    assert web.queries == []
    assert llm.call_count == 1


def test_web_general_trigger_capped_by_its_sub_limit_while_flag_still_searches(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=1)
    cap.try_acquire(NOW, general=True)

    general = ask_web(conn, sent, FakeLLM([reply(source="general")]), FakeSearch(), web_cap=cap)
    flagged = ask_web(conn, sent, FakeLLM([flag_reply(), web_reply()]), FakeSearch(), web_cap=cap)

    assert general.web_search == "capped"
    assert flagged.web_search == "used"


def test_web_general_trigger_takes_a_general_slot(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=3)

    ask_web(conn, sent, FakeLLM([reply(source="general"), web_reply()]), FakeSearch(), web_cap=cap)

    assert cap.used(NOW) == 1 and cap.used(NOW, general=True) == 1


def test_web_flag_trigger_takes_a_plain_slot(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=3)

    ask_web(conn, sent, FakeLLM([flag_reply(), web_reply()]), FakeSearch(), web_cap=cap)

    assert cap.used(NOW) == 1 and cap.used(NOW, general=True) == 0


@pytest.mark.parametrize("error", [WebSearchError("Tavily returned HTTP 500"), RuntimeError("bug")])
def test_web_failed_search_keeps_first_answer(conn, search, error):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, FakeSearch(error=error))

    assert result.web_search == "failed"
    assert result.answer == "First answer."
    assert llm.call_count == 1


def test_web_cap_is_taken_before_the_search_so_a_failure_counts(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5)

    ask_web(conn, sent, FakeLLM([flag_reply()]), FakeSearch(error=WebSearchError("down")), web_cap=cap)

    assert cap.used(NOW) == 1


@pytest.mark.parametrize("results", [[], [WebResult(url="javascript:alert(1)", title="x", content="y")]])
def test_web_empty_results(conn, search, results):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, FakeSearch(results=results))

    assert result.web_search == "empty"
    assert llm.call_count == 1
    assert result.answer == "First answer."


def test_web_non_http_results_filtered_before_the_prompt(conn, search):
    sent = sent_story(conn)
    bad = WebResult(url="ftp://bad.example/x", title="Bad", content="zqxbadmarker")
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, FakeSearch(results=[bad, R1]))

    assert "zqxbadmarker" not in llm.calls[1].prompt
    assert result.web_results_used == (R1,)


def test_web_skipped_when_first_call_was_slow(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    cap = DailyCap(5)
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, web, web_cap=cap, clock=Ticks(100.0, 131.0), skip_after_seconds=30)

    assert result.web_search == "skipped"
    assert web.queries == []
    assert cap.used(NOW) == 0
    assert llm.call_count == 1
    assert result.web_search_unavailable is True


def test_web_not_skipped_at_exactly_the_limit(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply()])

    result = ask_web(conn, sent, llm, FakeSearch(), clock=Ticks(100.0, 130.0), skip_after_seconds=30)

    assert result.web_search == "used"


def test_web_skip_default_is_config():
    import inspect

    params = inspect.signature(chat.answer_question).parameters
    assert params["skip_after_seconds"].default == config.WEB_SEARCH_SKIP_AFTER_SECONDS == 30
    assert params["search_on_general"].default is config.WEB_SEARCH_ON_GENERAL_KNOWLEDGE


# --- stage 2 ---


def test_web_second_prompt_adds_web_section_first_has_none(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, FakeSearch())

    first, second = llm.calls
    assert "<web>" not in first.prompt
    assert '<result n="1" site="one.example"' in second.prompt
    assert '<result n="2" site="two.example"' in second.prompt
    assert second.system == CHAT_SYSTEM and second.schema is ChatAnswer
    assert second.prompt.replace(second.prompt[second.prompt.index("<web>"):second.prompt.index("</web>\n\n") + 8], "") \
        == first.prompt
    assert result.prompt_chars == len(second.prompt)


@pytest.mark.parametrize(
    "error", [LLMError("Gemini busy"), RuntimeError("unexpected"), ValueError("bad"), web_reply(answer="   ")],
)
def test_web_second_call_failure_keeps_first_answer(conn, search, error):
    sent = sent_story(conn)
    first_cited = [sent.story.article_ids[0]]
    llm = FakeLLM([flag_reply(cited=first_cited), error])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.answer == "First answer."
    assert result.cited_ids == tuple(first_cited)
    assert result.web_search == "failed"
    assert result.web_results_used == ()
    assert result.prompt_chars == len(llm.calls[0].prompt)
    assert result.source == "articles"


def test_web_second_call_invalid_output_keeps_first_answer(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), {"answer": "missing fields"}])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.answer == "First answer."
    assert result.web_search == "failed"


def test_web_second_call_needs_web_search_is_ignored(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([flag_reply(), web_reply(needs_web_search=True, search_query="again", web_cited=[1])])

    result = ask_web(conn, sent, llm, web)

    assert len(web.queries) == 1
    assert llm.call_count == 2
    assert result.search_query == "artemis launch date"


def test_web_cited_out_of_range_and_duplicates_dropped(conn, search, caplog):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[0, 2, 5, 2, -1, 1])])

    with caplog.at_level(logging.WARNING, logger="briefly.chat.answer"):
        result = ask_web(conn, sent, llm, FakeSearch(results=[R1, R2]))

    assert result.web_results_used == (R2, R1)  # citation order kept
    assert "dropped web citations" in caplog.text


def test_web_cited_all_invalid_web_source_becomes_general(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(source="web", web_cited=[7])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.web_results_used == ()
    assert result.source == "general"
    assert result.web_search == "used"


def test_web_stage1_web_cited_is_ignored(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([web_reply(answer="Only articles.", source="articles", web_cited=[1, 2])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.web_results_used == ()
    assert result.source == "articles"


def test_web_stage1_web_cited_with_search_disabled_is_ignored(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([web_reply(answer="Hm.", source="web", web_cited=[1], needs_web_search=True)])

    result = ask_web(conn, sent, llm, None)

    assert result.web_results_used == ()
    assert result.source == "general"


def test_web_second_answer_citations_validated(conn, search):
    sent = sent_story(conn)
    story_id = sent.story.article_ids[1]
    llm = FakeLLM([flag_reply(), web_reply(cited=[story_id, 4242], source="mixed", web_cited=[1])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.cited_ids == (story_id,)
    assert ids(result.cited_articles) == [story_id]
    assert result.source == "mixed"


@pytest.mark.parametrize(
    "model_source, cited, web_cited, expected",
    [
        ("web", [], [1], "web"),
        ("articles", [], [1], "web"),  # a valid web citation wins
        ("general", [], [1], "web"),
        ("articles", [3], [1], "mixed"),
        ("web", [3], [1], "mixed"),
        ("web", [], [], "general"),  # "web" without a web citation can't be right
        ("web", [3], [], "mixed"),  # ...and general with article citations is mixed
        ("mixed", [], [], "mixed"),
    ],
)
def test_reconcile_source_web_rules(model_source, cited, web_cited, expected):
    assert chat.reconcile_source(model_source, cited, web_cited=web_cited, story_id=1) == expected


def test_web_used_reply_source_and_model(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(source="web", web_cited=[2])], model="second-model")

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.source == "web"
    assert result.web_results_used == (R2,)
    assert result.model == "second-model"
    assert result.needs_web_search is True  # the first answer's flag
    assert result.web_search_unavailable is False


# --- notes: unavailable / found nothing ---


def test_web_found_nothing_on_flag_when_nothing_cited(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(source="general", web_cited=[])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.web_search == "used"
    assert result.web_search_found_nothing is True
    assert result.web_search_unavailable is False


def test_web_found_nothing_not_on_general_trigger(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(source="general"), web_reply(source="general", web_cited=[])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.web_search == "used"
    assert result.web_search_found_nothing is False
    assert result.web_search_unavailable is False


def test_web_found_nothing_false_when_cited(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    assert ask_web(conn, sent, llm, FakeSearch()).web_search_found_nothing is False


@pytest.mark.parametrize("status_case", ["disabled", "capped", "failed", "empty"])
def test_web_general_trigger_without_search_has_no_unavailable_note(conn, search, status_case):
    sent = sent_story(conn)
    web = {"disabled": None, "capped": FakeSearch(), "failed": FakeSearch(error=WebSearchError("x")),
           "empty": FakeSearch(results=[])}[status_case]
    cap = DailyCap(0) if status_case == "capped" else None

    result = ask_web(conn, sent, FakeLLM([reply(source="general")]), web, web_cap=cap)

    assert result.web_search == status_case
    assert result.web_search_unavailable is False
    assert result.web_search_found_nothing is False


def test_chat_reply_defaults_are_no_web():
    result = chat.ChatReply(answer="a", cited_ids=(), cited_articles=(), used_background=False, background_ids=(),
                            prompt_chars=1, model="m", source="articles", needs_web_search=False, search_query="")

    assert (result.web_search, result.web_results_used, result.web_trigger) == ("not-needed", (), "none")
    assert not result.web_search_unavailable and not result.web_search_found_nothing


# --- logging ---


def info_line(caplog):
    (line,) = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and "answered" in r.getMessage()]
    return line


def test_web_info_line_has_trigger_and_status(conn, search, caplog):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    with caplog.at_level(logging.INFO, logger="briefly.chat.answer"):
        ask_web(conn, sent, llm, FakeSearch())

    line = info_line(caplog)
    assert "web_trigger=flag" in line
    assert "web_search=used" in line
    assert "web cited [1]" in line


def test_web_info_line_when_not_needed(conn, search, caplog):
    sent = sent_story(conn)

    with caplog.at_level(logging.INFO, logger="briefly.chat.answer"):
        ask_web(conn, sent, FakeLLM([reply()]), FakeSearch())

    line = info_line(caplog)
    assert "web_trigger=none" in line and "web_search=not-needed" in line


SECRET_Q = "zqxquestionmarker"
SECRET_S = "zqxsearchmarker"


@pytest.mark.parametrize(
    "case",
    ["used", "failed-websearcherror", "failed-other", "empty", "capped", "skipped", "stage2-llm", "stage2-other",
     "fallback-query"],
)
def test_web_logs_never_contain_question_or_query(conn, search, caplog, case):
    sent = sent_story(conn)
    query = "" if case == "fallback-query" else f"{SECRET_S} query"
    second = {
        "stage2-llm": LLMError("busy"),
        "stage2-other": RuntimeError(f"bug with {SECRET_Q} {SECRET_S}"),
    }.get(case, web_reply(web_cited=[1, 9]))
    error = {
        "failed-websearcherror": WebSearchError("Tavily returned HTTP 500"),
        "failed-other": RuntimeError(f"boom {SECRET_S} {SECRET_Q}"),
    }.get(case)
    web = FakeSearch(results=[] if case == "empty" else [R1], error=error)
    kwargs = {}
    if case == "capped":
        kwargs["web_cap"] = DailyCap(0)
    if case == "skipped":
        kwargs["clock"] = Ticks(0.0, 999.0)

    with caplog.at_level(logging.DEBUG):
        ask_web(conn, sent, FakeLLM([flag_reply(search_query=query), second]), web,
                question=f"What about {SECRET_Q}?", **kwargs)

    assert caplog.records  # something was logged
    assert SECRET_Q not in caplog.text
    assert SECRET_S not in caplog.text
    assert "web_trigger=flag" in info_line(caplog)


# --- per-user web allowance and usage counters (M6 step 3) ---------------------------------


def test_web_not_allowed_is_capped_without_search_or_global_cap(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    cap = DailyCap(5)
    llm = FakeLLM([flag_reply()])

    result = ask_web(conn, sent, llm, web, web_cap=cap, allow_web=False)

    assert result.web_search == "capped"
    assert web.queries == []
    assert cap.used(NOW) == 0 and cap.used(NOW, general=True) == 0
    assert llm.call_count == 1
    assert result.answer == "First answer."


def test_web_not_allowed_flagged_answer_gets_the_unavailable_note(conn, search):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([flag_reply()]), FakeSearch(), allow_web=False)

    assert result.web_search_unavailable is True


def test_web_not_allowed_general_answer_gets_no_note(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()

    result = ask_web(conn, sent, FakeLLM([reply(source="general")]), web, allow_web=False)

    assert result.web_search == "capped"
    assert web.queries == []
    assert result.web_search_unavailable is False


def test_web_not_allowed_without_search_function_stays_disabled(conn, search):
    sent = sent_story(conn)

    assert ask_web(conn, sent, FakeLLM([flag_reply()]), None, allow_web=False).web_search == "disabled"


def test_web_not_allowed_answer_from_articles_is_not_needed(conn, search):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([reply()]), FakeSearch(), allow_web=False)

    assert result.web_search == "not-needed"


def test_web_slow_first_call_is_skipped_even_when_not_allowed(conn, search):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([flag_reply()]), FakeSearch(), allow_web=False,
                     clock=Ticks(100.0, 131.0), skip_after_seconds=30)

    assert result.web_search == "skipped"


def test_web_allowed_by_default_searches(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()

    result = ask_web(conn, sent, FakeLLM([flag_reply(), web_reply(web_cited=[1])]), web)

    assert result.web_search == "used"
    assert web.queries == ["artemis launch date"]


# llm_calls


def test_llm_calls_is_one_without_a_search(conn, search):
    sent = sent_story(conn)

    assert ask_web(conn, sent, FakeLLM([reply()]), FakeSearch()).llm_calls == 1


def test_llm_calls_is_two_after_a_successful_second_stage(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, FakeSearch())

    assert result.llm_calls == 2 == llm.call_count


@pytest.mark.parametrize("error", [LLMError("Gemini busy"), RuntimeError("bug"), {"answer": "missing fields"}])
def test_llm_calls_is_two_when_the_second_stage_fails(conn, search, error):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([flag_reply(), error]), FakeSearch())

    assert result.web_search == "failed"
    assert result.llm_calls == 2


@pytest.mark.parametrize(
    "case", ["disabled", "capped", "not-allowed", "skipped", "search-failed", "empty"],
)
def test_llm_calls_is_one_when_no_second_stage_ran(conn, search, case):
    sent = sent_story(conn)
    web = {"disabled": None, "search-failed": FakeSearch(error=WebSearchError("x")),
           "empty": FakeSearch(results=[])}.get(case, FakeSearch())
    kwargs = {
        "capped": {"web_cap": DailyCap(0)},
        "not-allowed": {"allow_web": False},
        "skipped": {"clock": Ticks(0.0, 100.0), "skip_after_seconds": 30},
    }.get(case, {})

    result = ask_web(conn, sent, FakeLLM([flag_reply()]), web, **kwargs)

    assert result.llm_calls == 1


# web_search_ran


@pytest.mark.parametrize(
    "status, ran",
    [
        ("used", True), ("empty", True), ("failed", True),
        ("capped", False), ("skipped", False), ("disabled", False), ("not-needed", False),
    ],
)
def test_web_search_ran_per_status(status, ran):
    result = chat.ChatReply(answer="a", cited_ids=(), cited_articles=(), used_background=False, background_ids=(),
                            prompt_chars=1, model="m", source="articles", needs_web_search=True, search_query="q",
                            web_search=status)

    assert result.web_search_ran is ran


def test_chat_reply_default_llm_calls_is_one():
    result = chat.ChatReply(answer="a", cited_ids=(), cited_articles=(), used_background=False, background_ids=(),
                            prompt_chars=1, model="m", source="articles", needs_web_search=False, search_query="")

    assert result.llm_calls == 1
    assert result.web_search_ran is False


@pytest.mark.parametrize(
    "case, ran",
    [("used", True), ("empty", True), ("search-failed", True), ("stage2-failed", True),
     ("not-allowed", False), ("capped", False)],
)
def test_web_search_ran_from_answer_question(conn, search, case, ran):
    sent = sent_story(conn)
    web = {"empty": FakeSearch(results=[]), "search-failed": FakeSearch(error=WebSearchError("x"))}.get(case, FakeSearch())
    second = LLMError("busy") if case == "stage2-failed" else web_reply(web_cited=[1])
    kwargs = {"not-allowed": {"allow_web": False}, "capped": {"web_cap": DailyCap(0)}}.get(case, {})

    result = ask_web(conn, sent, FakeLLM([flag_reply(), second]), web, **kwargs)

    assert result.web_search_ran is ran
    assert (web.queries != []) is ran


# --- "asked" trigger: the question itself asks for a search ----------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Check what happened next",
        "what happened next?",
        "Any updates on this?",
        "search for the report",
        "What is the latest on X?",
        "Can you look it up?",
        "What is happening right now?",
        "what happened after that",
        "anything new since then?",
        "google it",
        "check online for reviews",
        "do a web search",
    ],
)
def test_asks_for_search_matches_requests_for_newer_news(question):
    assert chat.asks_for_search(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Why did the agents write poems?",
        "Why does it matter now?",  # bare "now" is too common to count
        "What did they say today?",  # bare "today" too
        "Who checked the code?",  # "checked" is not "check"
        "Do checkpoints help?",
        "Researchers said",  # "search" inside a word
        "",
        "Is it still paused currently?",
        # reviewer false positives: trigger words used in ordinary questions
        "How does Google make money from this?",
        "How does this compare to Google Gemini?",
        "Why is search hard for LLMs?",
        "What is a check digit?",
        "Check the numbers again",
        "Can you double-check that claim?",
        "Is this the latest version of GPT?",
        "Who are the latest signatories?",
        "What did they announce this week?",
        "Did the team update on that?",
        "What happened after the merger in 2010?",
        "Are they still searching for survivors?",
        "Did they fact-check it?",
    ],
)
def test_asks_for_search_ignores_ordinary_questions(question):
    assert chat.asks_for_search(question) is False


def test_asked_articles_answer_to_check_what_happened_next_searches(conn, search):
    """Live regression: Flash-Lite answered this from the articles and never flagged it."""
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(cited=[sent.story.article_ids[0]], source="articles"), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, web, question="Check what happened next")

    assert result.web_trigger == "asked"
    assert result.web_search == "used"
    assert llm.call_count == 2 == result.llm_calls
    assert len(web.queries) == 1
    assert "Check what happened next" in web.queries[0]
    assert web.queries[0] == chat.fallback_query(sent.story.headline, "Check what happened next")


def test_asked_uses_the_model_search_query_when_present(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(source="articles", search_query="  artemis  delay \n update "), web_reply()])

    result = ask_web(conn, sent, llm, web, question="Any updates on this?")

    assert web.queries == ["artemis delay update"]
    assert result.search_query == "artemis delay update"


def test_flag_wins_over_asked(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([flag_reply(), web_reply()])

    assert ask_web(conn, sent, llm, FakeSearch(), question="What happened next?").web_trigger == "flag"


def test_asked_wins_over_general(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=3)
    llm = FakeLLM([reply(source="general"), web_reply()])

    result = ask_web(conn, sent, llm, FakeSearch(), question="What's the latest?", web_cap=cap)

    assert result.web_trigger == "asked"
    assert cap.used(NOW, general=True) == 0


def test_asked_searches_with_search_on_general_off(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(source="articles"), web_reply()])

    result = ask_web(conn, sent, llm, web, question="Can you look it up?", search_on_general=False)

    assert result.web_trigger == "asked"
    assert len(web.queries) == 1


def test_asked_takes_a_plain_cap_slot(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=3)

    ask_web(conn, sent, FakeLLM([reply(), web_reply()]), FakeSearch(), web_cap=cap, question="Any news?")

    assert cap.used(NOW) == 1 and cap.used(NOW, general=True) == 0


def test_asked_not_blocked_by_an_exhausted_general_sub_limit(conn, search):
    sent = sent_story(conn)
    cap = DailyCap(5, general_limit=1)
    cap.try_acquire(NOW, general=True)

    result = ask_web(conn, sent, FakeLLM([reply(), web_reply()]), FakeSearch(), web_cap=cap, question="Any news?")

    assert result.web_search == "used"


def test_asked_with_search_disabled_gets_no_unavailable_note(conn, search):
    """No search configured at all: a note on every such question would only nag."""
    sent = sent_story(conn)
    llm = FakeLLM([reply()])

    result = ask_web(conn, sent, llm, None, question="What happened next?")

    assert result.web_trigger == "asked"
    assert result.web_search == "disabled"
    assert result.web_search_unavailable is False
    assert llm.call_count == 1


def test_asked_with_global_cap_reached_gets_the_unavailable_note(conn, search):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([reply()]), FakeSearch(), web_cap=DailyCap(0), question="What happened next?")

    assert result.web_search == "capped"
    assert result.web_search_unavailable is True


@pytest.mark.parametrize("web", [FakeSearch(error=WebSearchError("down")), FakeSearch(results=[])],
                         ids=["failed", "empty"])
def test_asked_with_failing_or_empty_search_gets_the_unavailable_note(conn, search, web):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([reply()]), web, question="What happened next?")

    assert result.web_search in ("failed", "empty")
    assert result.web_search_unavailable is True


def test_asked_with_slow_first_call_gets_the_unavailable_note(conn, search):
    sent = sent_story(conn)

    result = ask_web(conn, sent, FakeLLM([reply()]), FakeSearch(), question="What happened next?",
                     clock=Ticks(0.0, 100.0), skip_after_seconds=30)

    assert result.web_search == "skipped"
    assert result.web_search_unavailable is True


def test_asked_used_but_nothing_cited_is_found_nothing(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(), web_reply("Nothing new.", source="articles")])

    result = ask_web(conn, sent, llm, FakeSearch(), question="What happened next?")

    assert result.web_search == "used"
    assert result.web_search_found_nothing is True
    assert result.web_search_unavailable is False


def test_asked_used_and_cited_is_not_found_nothing(conn, search):
    sent = sent_story(conn)
    llm = FakeLLM([reply(), web_reply(web_cited=[1])])

    result = ask_web(conn, sent, llm, FakeSearch(), question="What happened next?")

    assert result.web_search_found_nothing is False
    assert result.web_search_unavailable is False


def test_asked_not_allowed_is_capped_with_the_note(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    cap = DailyCap(5)

    result = ask_web(conn, sent, FakeLLM([reply()]), web, web_cap=cap, allow_web=False, question="Any updates?")

    assert result.web_trigger == "asked"
    assert result.web_search == "capped"
    assert web.queries == []
    assert cap.used(NOW) == 0
    assert result.web_search_unavailable is True


def test_ordinary_question_answered_from_articles_never_searches(conn, search):
    sent = sent_story(conn)
    web = FakeSearch()
    llm = FakeLLM([reply(cited=[sent.story.article_ids[0]], source="articles", search_query="stray")])

    result = ask_web(conn, sent, llm, web, question="Why did the agents write poems?")

    assert result.web_trigger == "none"
    assert result.web_search == "not-needed"
    assert web.queries == []
    assert result.web_search_unavailable is False


def test_chat_system_tells_the_model_to_flag_missing_story_facts():
    flat = " ".join(CHAT_SYSTEM.split())
    assert "Then set needs_web_search to true, because a web search may find it" in flat
    assert "unless a <web> section is already present" in flat
