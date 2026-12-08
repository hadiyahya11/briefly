"""Tests for briefly.digest.digest: FakeLLM only, temp SQLite, in-memory Qdrant, fixed now."""
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from qdrant_client import models

from briefly import config, db
from briefly.cluster import Cluster
from briefly.digest import digest as dg
from briefly.digest.digest import (
    Digest,
    DigestStory,
    align_stories,
    build_topic_digest,
    echo_digest,
    fake_digest_llm,
    match_answers,
    prompt_articles,
    run_digests,
    save_digest,
    select_stories,
)
from briefly.index import store
from briefly.llm.client import FakeLLM, LLMError
from briefly.llm.prompts import DIGEST_SYSTEM
from briefly.llm.schemas import StorySummary, TopicDigest
from briefly.sources import Topic

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


# --- helpers -----------------------------------------------------------------


def add_article(conn, n, *, source="Outlet", hours_ago=1, topic="ai", text="Body text.", title=None):
    """Insert article ``n`` published ``hours_ago`` before NOW; return its SQLite id."""
    with conn:
        db.insert_article(
            conn, url=f"https://example.com/{n}", content_hash=f"hash-{n}", topic=topic, source=source,
            title=title or f"Story {n}", published_at=NOW - timedelta(hours=hours_ago), text=text,
        )
    return conn.execute("SELECT id FROM articles WHERE url = ?", (f"https://example.com/{n}",)).fetchone()["id"]


def cluster(ids, sources=("S",), latest=NOW, topic="ai"):
    return Cluster(topic=topic, article_ids=tuple(ids), sources=frozenset(sources), latest=latest)


def answer(n, ids, **kwargs):
    fields = dict(story_n=n, headline=f"Headline {n}", summary=f"Summary {n}.", source_ids=list(ids))
    fields.update(kwargs)
    return StorySummary(**fields)


def row(id, source, hours_ago):
    """A dict standing in for an sqlite3.Row."""
    return {"id": id, "source": source, "published_at": db.to_utc_iso(NOW - timedelta(hours=hours_ago))}


def patch_clusters(monkeypatch, clusters_by_topic):
    """Replace cluster_topic with a lookup; return the list of (topic, now) calls."""
    calls = []

    def fake_cluster_topic(conn, client, topic, *, now=None, **kwargs):
        calls.append((topic, now))
        return list(clusters_by_topic.get(topic, []))

    monkeypatch.setattr(dg, "cluster_topic", fake_cluster_topic)
    return calls


def mapping(pairs):
    """match_answers output as {cluster index: headline} for readable asserts."""
    return {index: a.headline for index, a in pairs}


A, B, C = cluster((1, 2), ("BBC", "Guardian")), cluster((3, 4), ("BBC", "Verge")), cluster((5,), ("Nature",))
ABC = [A, B, C]


# --- prompt_articles -------------------------------------------------------------


def test_prompt_articles_under_limit_returns_all_in_order():
    rows = [row(3, "A", 1), row(1, "B", 5), row(2, "A", 2)]

    assert prompt_articles(rows, limit=3) == rows


def test_prompt_articles_caps_and_keeps_one_per_source():
    rows = [row(i, "Big", hours_ago=i) for i in range(1, 7)] + [row(7, "Small", 50), row(8, "Tiny", 60)]

    chosen = prompt_articles(rows, limit=4)

    assert len(chosen) == 4
    assert {r["source"] for r in chosen} == {"Big", "Small", "Tiny"}
    assert [r["id"] for r in chosen] == [1, 2, 7, 8]  # Big's two most recent, original order


def test_prompt_articles_more_sources_than_slots_prefers_fresher_sources():
    rows = [row(1, "Old", 30), row(2, "Fresh", 1), row(3, "Mid", 5), row(4, "Older", 40)]

    chosen = prompt_articles(rows, limit=2)

    assert [r["id"] for r in chosen] == [2, 3]


def test_prompt_articles_keeps_original_order_not_recency():
    rows = [row(10, "A", 1), row(5, "B", 9), row(7, "C", 3)]

    chosen = prompt_articles(rows, limit=2)

    assert [r["id"] for r in chosen] == [10, 7]


def test_prompt_articles_picks_each_sources_newest():
    rows = [row(1, "A", 10), row(2, "A", 1), row(3, "B", 2), row(4, "B", 20), row(5, "C", 30)]

    chosen = prompt_articles(rows, limit=3)

    assert [r["id"] for r in chosen] == [2, 3, 5]


def test_prompt_articles_default_limit_is_config():
    rows = [row(i, f"S{i}", i) for i in range(1, 20)]

    assert len(prompt_articles(rows)) == config.DIGEST_MAX_ARTICLES_PER_STORY


# --- select_stories --------------------------------------------------------------


def test_select_stories_returns_clusters_with_rows_in_rank_order(conn, monkeypatch):
    a, b, c = (add_article(conn, n) for n in range(3))
    patch_clusters(monkeypatch, {"ai": [cluster((b, a)), cluster((c,))]})

    selected = select_stories(conn, None, "ai", now=NOW)

    assert [cl.article_ids for cl, _ in selected] == [(b, a), (c,)]
    assert [[r["id"] for r in rows] for _, rows in selected] == [[b, a], [c]]


def test_select_stories_caps_number_of_stories(conn, monkeypatch):
    ids = [add_article(conn, n) for n in range(4)]
    patch_clusters(monkeypatch, {"ai": [cluster((i,)) for i in ids]})

    selected = select_stories(conn, None, "ai", now=NOW, stories=2)

    assert [cl.article_ids for cl, _ in selected] == [(ids[0],), (ids[1],)]


def test_select_stories_passes_now_to_clustering(conn, monkeypatch):
    calls = patch_clusters(monkeypatch, {})

    select_stories(conn, None, "science", now=NOW)

    assert calls == [("science", NOW)]


def test_select_stories_rebuilds_cluster_from_rows_found(conn, monkeypatch, caplog):
    a = add_article(conn, 1, source="BBC", hours_ago=5)
    b = add_article(conn, 2, source="Guardian", hours_ago=3)
    stale = cluster((a, 9999, b), sources=("BBC", "Ghost", "Guardian"), latest=NOW)
    patch_clusters(monkeypatch, {"ai": [stale]})

    with caplog.at_level(logging.WARNING):
        ((rebuilt, rows),) = select_stories(conn, None, "ai", now=NOW)

    assert rebuilt.article_ids == (a, b)
    assert rebuilt.sources == frozenset({"BBC", "Guardian"})
    assert rebuilt.latest == NOW - timedelta(hours=3)
    assert rebuilt.topic == "ai"
    assert [r["id"] for r in rows] == [a, b]
    assert "9999" in caplog.text


def test_select_stories_complete_cluster_is_unchanged(conn, monkeypatch):
    a = add_article(conn, 1)
    original = cluster((a,), sources=("Original",), latest=NOW)
    patch_clusters(monkeypatch, {"ai": [original]})

    ((selected, _),) = select_stories(conn, None, "ai", now=NOW)

    assert selected is original


def test_select_stories_skips_cluster_with_no_rows(conn, monkeypatch):
    a = add_article(conn, 1)
    patch_clusters(monkeypatch, {"ai": [cluster((9998, 9999)), cluster((a,))]})

    selected = select_stories(conn, None, "ai", now=NOW)

    assert [cl.article_ids for cl, _ in selected] == [(a,)]


# --- match_answers -----------------------------------------------------------------


def test_match_answers_exact_story_n():
    answers = [answer(1, [1]), answer(2, [3]), answer(3, [5])]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1", 1: "Headline 2", 2: "Headline 3"}


def test_match_answers_out_of_order_answers_use_story_n():
    answers = [answer(3, [5]), answer(1, [1]), answer(2, [3])]

    pairs = match_answers("ai", ABC, answers)

    assert mapping(pairs) == {0: "Headline 1", 1: "Headline 2", 2: "Headline 3"}
    assert [i for i, _ in pairs] == [0, 1, 2]  # sorted by cluster index


def test_match_answers_skipped_middle_story():
    answers = [answer(1, [1]), answer(3, [5])]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1", 2: "Headline 3"}


def test_match_answers_story_n_contradicted_by_citations(caplog):
    """The model skipped B and numbered C's answer 2: its citations win."""
    answers = [answer(1, [1]), answer(2, [5])]

    with caplog.at_level(logging.WARNING):
        pairs = match_answers("ai", ABC, answers)

    assert mapping(pairs) == {0: "Headline 1", 2: "Headline 2"}
    assert "cites only other stories' ids" in caplog.text


def test_match_answers_story_n_with_mixed_citations_is_not_contradicted():
    answers = [answer(1, [1, 3])]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1"}


def test_match_answers_story_n_with_only_unknown_ids_is_kept():
    """Hallucinated ids point to no other story, so story_n isn't contradicted."""
    answers = [answer(2, [99])]

    assert mapping(match_answers("ai", ABC, answers)) == {1: "Headline 2"}


def test_match_answers_duplicate_story_n_resolved_by_citations():
    answers = [answer(1, [1], headline="first"), answer(1, [3], headline="second")]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "first", 1: "second"}


def test_match_answers_duplicate_story_n_without_citations_by_position():
    answers = [answer(1, [], headline="first"), answer(1, [], headline="second")]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "first", 1: "second"}


@pytest.mark.parametrize("bad_n", [0, -1, 4, 99])
def test_match_answers_out_of_range_story_n_uses_citations(bad_n):
    answers = [answer(bad_n, [5])]

    assert mapping(match_answers("ai", ABC, answers)) == {2: f"Headline {bad_n}"}


def test_match_answers_out_of_range_without_citations_by_position():
    answers = [answer(1, [1]), answer(7, [])]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1", 1: "Headline 7"}


def test_match_answers_citation_less_answer_dropped_when_position_taken(caplog):
    """A vague answer can't take the cluster a well-cited one belongs to."""
    answers = [answer(8, [], headline="vague"), answer(9, [1], headline="cited")]

    with caplog.at_level(logging.WARNING):
        pairs = match_answers("ai", ABC, answers)

    assert mapping(pairs) == {0: "cited"}
    assert "dropped" in caplog.text


def test_match_answers_extra_answer_beyond_clusters_dropped():
    answers = [answer(1, [1]), answer(2, [3]), answer(3, [5]), answer(4, [])]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1", 1: "Headline 2", 2: "Headline 3"}


def test_match_answers_tie_prefers_own_position():
    answers = [answer(1, [1]), answer(7, [], headline="vague"), answer(7, [3, 5], headline="split")]

    assert mapping(match_answers("ai", ABC, answers)) == {0: "Headline 1", 1: "vague", 2: "split"}


def test_match_answers_prefers_cluster_with_most_cited_ids():
    answers = [answer(9, [3, 5, 6])]
    clusters = [A, B, cluster((5, 6), ("X", "Y"))]

    assert mapping(match_answers("ai", clusters, answers)) == {2: "Headline 9"}


def test_match_answers_no_answers_returns_empty(caplog):
    with caplog.at_level(logging.WARNING):
        assert match_answers("ai", ABC, []) == []

    assert "stories without an answer: [1, 2, 3]" in caplog.text


# --- align_stories -------------------------------------------------------------------


def test_align_stories_ranks_consecutive_after_skip():
    stories = align_stories("ai", ABC, [answer(1, [1]), answer(3, [5])])

    assert [(s.rank, s.cluster) for s in stories] == [(1, A), (2, C)]


def test_align_stories_drops_foreign_cited_ids(caplog):
    with caplog.at_level(logging.WARNING):
        (story,) = align_stories("ai", [A], [answer(1, [2, 99, 3, 1])])

    assert story.cited_ids == (2, 1)
    assert "[99, 3]" in caplog.text


def test_align_stories_deduplicates_cited_ids_keeping_order():
    (story,) = align_stories("ai", [A], [answer(1, [2, 2, 1])])

    assert story.cited_ids == (2, 1)


@pytest.mark.parametrize("cited", [[], [99, 100]])
def test_align_stories_no_valid_citation_cites_whole_cluster(cited):
    (story,) = align_stories("ai", [A], [answer(1, cited)])

    assert story.cited_ids == A.article_ids


def test_align_stories_single_source_clears_agreements_and_differences():
    (story,) = align_stories("ai", [C], [answer(1, [5], agreements=["x"], differences=["y"])])

    assert story.agreements == ()
    assert story.differences == ()


def test_align_stories_multi_source_keeps_bullets_stripped_and_non_empty():
    (story,) = align_stories(
        "ai", [A], [answer(1, [1], agreements=["  same date ", "", "   "], differences=["\tnumbers differ\n"])]
    )

    assert story.agreements == ("same date",)
    assert story.differences == ("numbers differ",)


def test_align_stories_strips_headline_and_summary():
    (story,) = align_stories("ai", [A], [answer(1, [1], headline="  H  ", summary="\nS.\n")])

    assert (story.headline, story.summary) == ("H", "S.")


def test_align_stories_returns_digest_story_instances():
    (story,) = align_stories("ai", [A], [answer(1, [1])])

    assert isinstance(story, DigestStory)
    assert isinstance(story.agreements, tuple)


def test_align_stories_no_answers_returns_empty_list():
    assert align_stories("ai", ABC, []) == []


# --- build_topic_digest --------------------------------------------------------------


@pytest.fixture
def two_clusters(conn, monkeypatch):
    """Story 1: two outlets; story 2: one. Returns their clusters."""
    a = add_article(conn, 1, source="BBC", title="Chips BBC")
    b = add_article(conn, 2, source="Guardian", title="Chips Guardian")
    c = add_article(conn, 3, source="Nature", title="Comet")
    clusters = [cluster((a, b), ("BBC", "Guardian")), cluster((c,), ("Nature",))]
    patch_clusters(monkeypatch, {"ai": clusters})
    return clusters


def test_build_topic_digest_makes_exactly_one_llm_call(conn, two_clusters):
    llm = fake_digest_llm()

    digest = build_topic_digest(conn, None, llm, "ai", label="AI & Tech", now=NOW)

    (call,) = llm.calls
    assert call.schema is TopicDigest
    assert call.system == DIGEST_SYSTEM
    assert call.prompt.startswith("Topic: AI & Tech")
    assert digest.prompt_chars == len(call.prompt)


def test_build_topic_digest_returns_aligned_digest(conn, two_clusters):
    digest = build_topic_digest(conn, None, fake_digest_llm(), "ai", now=NOW)

    assert isinstance(digest, Digest)
    assert digest.topic == "ai"
    assert digest.created_at == NOW
    assert digest.model == "fake-echo"
    assert [s.cluster for s in digest.stories] == two_clusters
    assert [s.headline for s in digest.stories] == ["Chips BBC", "Comet"]


def test_build_topic_digest_label_defaults_to_topic_key(conn, two_clusters):
    llm = fake_digest_llm()

    build_topic_digest(conn, None, llm, "ai", now=NOW)

    assert llm.calls[0].prompt.startswith("Topic: ai\n")


def test_build_topic_digest_empty_window_makes_no_call(conn, monkeypatch):
    patch_clusters(monkeypatch, {})
    llm = FakeLLM([])

    assert build_topic_digest(conn, None, llm, "ai", now=NOW) is None
    assert llm.calls == []


def test_build_topic_digest_rejects_naive_now(conn, two_clusters):
    with pytest.raises(ValueError, match="timezone-aware"):
        build_topic_digest(conn, None, FakeLLM([]), "ai", now=datetime(2026, 12, 8))


def test_build_topic_digest_no_usable_story_raises(conn, two_clusters):
    llm = FakeLLM([TopicDigest(stories=[])])

    with pytest.raises(LLMError, match="no stories"):
        build_topic_digest(conn, None, llm, "ai", now=NOW)


def test_build_topic_digest_llm_error_propagates(conn, two_clusters):
    with pytest.raises(LLMError, match="quota"):
        build_topic_digest(conn, None, FakeLLM([LLMError("quota")]), "ai", now=NOW)


def test_build_topic_digest_caps_prompt_but_keeps_whole_cluster(conn, monkeypatch):
    ids = [add_article(conn, n, source=f"S{n % 2}", hours_ago=n + 1) for n in range(8)]
    patch_clusters(monkeypatch, {"ai": [cluster(ids, ("S0", "S1"))]})
    llm = fake_digest_llm()

    digest = build_topic_digest(conn, None, llm, "ai", now=NOW)

    assert llm.calls[0].prompt.count("<article ") == config.DIGEST_MAX_ARTICLES_PER_STORY
    assert digest.stories[0].cluster.article_ids == tuple(ids)


def test_build_topic_digest_stories_limit(conn, monkeypatch):
    ids = [add_article(conn, n) for n in range(4)]
    patch_clusters(monkeypatch, {"ai": [cluster((i,)) for i in ids]})

    digest = build_topic_digest(conn, None, fake_digest_llm(), "ai", now=NOW, stories=2)

    assert len(digest.stories) == 2


def test_build_topic_digest_unknown_model_when_last_model_missing(conn, two_clusters):
    class NoModelLLM:
        last_model = None

        def generate(self, prompt, schema, *, system):
            return echo_digest(prompt, schema, system)

    digest = build_topic_digest(conn, None, NoModelLLM(), "ai", now=NOW)

    assert digest.model == "unknown"


def vec(*components):
    v = np.zeros(config.DENSE_DIM, dtype=np.float32)
    v[: len(components)] = components
    return v


def test_build_topic_digest_end_to_end_with_real_clustering(conn):
    """Real cluster_topic on hand-built vectors: two near-identical articles form one 2-source story."""
    a = add_article(conn, 1, source="BBC", title="Chip rules")
    b = add_article(conn, 2, source="Guardian", title="Chip rules again")
    c = add_article(conn, 3, source="Verge", title="Phone review")
    client = store.get_client(":memory:")
    try:
        store.ensure_collection(client)
        client.upsert(
            collection_name=config.COLLECTION,
            points=[
                models.PointStruct(id=i, vector={store.DENSE_VECTOR: v.tolist()}, payload={})
                for i, v in {a: vec(1, 0), b: vec(0.99, 0.141), c: vec(0, 0, 1)}.items()
            ],
        )
        digest = build_topic_digest(conn, client, fake_digest_llm(), "ai", now=NOW)
    finally:
        client.close()

    first, second = digest.stories
    assert set(first.cluster.article_ids) == {a, b}
    assert first.agreements  # echo_digest fills them for multi-source stories
    assert second.cluster.article_ids == (c,)


# --- echo_digest ---------------------------------------------------------------------


def test_echo_digest_answers_every_story_citing_all_articles(conn, two_clusters):
    llm = fake_digest_llm()
    build_topic_digest(conn, None, llm, "ai", now=NOW)

    result = echo_digest(llm.calls[0].prompt, TopicDigest, DIGEST_SYSTEM)

    assert [s.story_n for s in result.stories] == [1, 2]
    assert [s.source_ids for s in result.stories] == [list(two_clusters[0].article_ids), [two_clusters[1].article_ids[0]]]
    assert result.stories[1].agreements == []


# --- save_digest / get_latest_digest ---------------------------------------------------


@pytest.fixture
def articles(conn):
    return [add_article(conn, n, source=f"S{n}") for n in range(5)]


def make_digest(ids, *, topic="ai", created_at=NOW, model="m"):
    s1 = DigestStory(
        rank=1, cluster=cluster((ids[2], ids[0], ids[1]), ("S0", "S1", "S2")),
        headline="First", summary="One.", agreements=("agree",), differences=("d1", "d2"),
        cited_ids=(ids[0], ids[2]),
    )
    s2 = DigestStory(
        rank=2, cluster=cluster((ids[3],), ("S3",)), headline="Second", summary="Two.",
        agreements=(), differences=(), cited_ids=(ids[3],),
    )
    return Digest(topic=topic, created_at=created_at, model=model, stories=(s1, s2))


def test_save_digest_round_trip(conn, articles):
    digest_id = save_digest(conn, make_digest(articles))

    stored = db.get_latest_digest(conn, "ai")

    assert stored.id == digest_id
    assert (stored.topic, stored.created_at, stored.model) == ("ai", NOW, "m")
    first, second = stored.stories
    assert [s.rank for s in stored.stories] == [1, 2]
    assert (first.headline, first.summary) == ("First", "One.")
    assert first.agreements == ("agree",)
    assert first.differences == ("d1", "d2")
    assert first.article_ids == (articles[2], articles[0], articles[1])  # cluster order
    assert first.cited_ids == (articles[2], articles[0])
    assert second.article_ids == second.cited_ids == (articles[3],)
    assert second.agreements == second.differences == ()


def test_save_digest_stores_lists_as_json(conn, articles):
    save_digest(conn, make_digest(articles))

    row = conn.execute("SELECT agreements_json, differences_json FROM digest_stories WHERE rank = 1").fetchone()

    assert json.loads(row["agreements_json"]) == ["agree"]
    assert json.loads(row["differences_json"]) == ["d1", "d2"]


def test_save_digest_cited_flag(conn, articles):
    save_digest(conn, make_digest(articles))

    flags = dict(conn.execute("SELECT article_id, cited FROM digest_story_articles").fetchall())

    assert flags == {articles[0]: 1, articles[1]: 0, articles[2]: 1, articles[3]: 1}


def test_save_digest_commits(conn, articles, tmp_path):
    save_digest(conn, make_digest(articles))

    other = db.connect(tmp_path / "test.sqlite")
    try:
        assert other.execute("SELECT COUNT(*) FROM digest_stories").fetchone()[0] == 2
    finally:
        other.close()


def test_latest_digest_wins(conn, articles):
    save_digest(conn, make_digest(articles, model="old", created_at=NOW - timedelta(days=1)))
    save_digest(conn, make_digest(articles, model="new"))
    save_digest(conn, make_digest(articles, model="older", created_at=NOW - timedelta(days=2)))

    assert db.get_latest_digest(conn, "ai").model == "new"


def test_latest_digest_same_second_later_insert_wins(conn, articles):
    save_digest(conn, make_digest(articles, model="first"))
    second_id = save_digest(conn, make_digest(articles, model="second"))

    assert db.get_latest_digest(conn, "ai").id == second_id


def test_latest_digest_is_per_topic(conn, articles):
    save_digest(conn, make_digest(articles, topic="ai", model="ai-model"))
    save_digest(conn, make_digest(articles, topic="science", model="sci-model"))

    assert db.get_latest_digest(conn, "ai").model == "ai-model"
    assert db.get_latest_digest(conn, "science").model == "sci-model"


def test_latest_digest_unknown_topic_is_none(conn, articles):
    save_digest(conn, make_digest(articles))

    assert db.get_latest_digest(conn, "cooking") is None


def count_digest_rows(conn):
    return tuple(
        conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("digests", "digest_stories", "digest_story_articles")
    )


def test_save_digest_failure_mid_save_leaves_no_rows(conn, articles, monkeypatch):
    real = db.insert_digest_story
    calls = []

    def fail_on_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(dg.db, "insert_digest_story", fail_on_second)

    with pytest.raises(RuntimeError, match="disk full"):
        save_digest(conn, make_digest(articles))

    assert count_digest_rows(conn) == (0, 0, 0)


def test_save_digest_unknown_article_rolls_back(conn, articles):
    """A cluster id missing from articles trips the foreign key: nothing is saved."""
    bad = make_digest(articles)
    broken_story = DigestStory(
        rank=3, cluster=cluster((9999,)), headline="x", summary="y",
        agreements=(), differences=(), cited_ids=(9999,),
    )
    bad = Digest(topic="ai", created_at=NOW, model="m", stories=(*bad.stories, broken_story))

    with pytest.raises(sqlite3.IntegrityError):
        save_digest(conn, bad)

    assert count_digest_rows(conn) == (0, 0, 0)


def test_save_digest_failure_keeps_previous_digest(conn, articles, monkeypatch):
    good_id = save_digest(conn, make_digest(articles, created_at=NOW - timedelta(hours=1)))
    monkeypatch.setattr(dg.db, "insert_digest_story", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))

    with pytest.raises(RuntimeError):
        save_digest(conn, make_digest(articles))

    assert db.get_latest_digest(conn, "ai").id == good_id


# --- run_digests -------------------------------------------------------------------------


TOPICS = [Topic("ai", "AI & Tech", ()), Topic("science", "Science", ()), Topic("sports", "Sports", ())]


@pytest.fixture
def three_topics(conn, monkeypatch):
    """ai and science have one story each; sports has none."""
    a = add_article(conn, 1, topic="ai")
    s = add_article(conn, 2, topic="science")
    return patch_clusters(monkeypatch, {"ai": [cluster((a,))], "science": [cluster((s,), topic="science")]})


def test_run_digests_saves_every_topic_with_stories(conn, three_topics):
    results, stats = run_digests(conn, None, fake_digest_llm(), TOPICS, now=NOW)

    assert [d.topic for d, _ in results] == ["ai", "science"]
    assert all(digest_id is not None for _, digest_id in results)
    assert stats == {"ok": 2, "empty": 1}
    assert db.get_latest_digest(conn, "science") is not None


def test_run_digests_failing_topic_is_isolated(conn, three_topics, caplog):
    def responder(prompt, schema, system):
        if prompt.startswith("Topic: AI"):
            return LLMError("quota gone")
        return echo_digest(prompt, schema, system)

    with caplog.at_level(logging.ERROR):
        results, stats = run_digests(conn, None, FakeLLM(responder), TOPICS, now=NOW)

    assert [d.topic for d, _ in results] == ["science"]
    assert stats["ok"] == 1 and stats["empty"] == 1 and stats["failed"] == 1
    assert db.get_latest_digest(conn, "ai") is None
    assert "quota gone" in caplog.text


def test_run_digests_unexpected_error_is_isolated(conn, three_topics):
    def responder(prompt, schema, system):
        if prompt.startswith("Topic: AI"):
            raise KeyError("bug")
        return echo_digest(prompt, schema, system)

    results, stats = run_digests(conn, None, FakeLLM(responder), TOPICS, now=NOW)

    assert stats["failed"] == 1
    assert stats["ok"] == 1


def test_run_digests_save_false_stores_nothing(conn, three_topics):
    results, stats = run_digests(conn, None, fake_digest_llm(), TOPICS, now=NOW, save=False)

    assert [digest_id for _, digest_id in results] == [None, None]
    assert stats["ok"] == 2
    assert count_digest_rows(conn) == (0, 0, 0)


def test_run_digests_all_topics_share_one_now(conn, three_topics):
    run_digests(conn, None, fake_digest_llm(), TOPICS, now=NOW)

    assert three_topics == [("ai", NOW), ("science", NOW), ("sports", NOW)]


def test_run_digests_uses_label_in_prompt(conn, three_topics):
    llm = fake_digest_llm()

    run_digests(conn, None, llm, TOPICS, now=NOW)

    assert [c.prompt.splitlines()[0] for c in llm.calls] == ["Topic: AI & Tech", "Topic: Science"]


def test_run_digests_one_llm_call_per_non_empty_topic(conn, three_topics):
    llm = fake_digest_llm()

    run_digests(conn, None, llm, TOPICS, now=NOW)

    assert llm.call_count == 2
