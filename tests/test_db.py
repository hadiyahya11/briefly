import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from briefly import db

PUBLISHED = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


def insert(conn, **overrides):
    fields = dict(
        url="https://example.com/a",
        content_hash="hash-a",
        topic="ai",
        source="Outlet",
        title="Title",
        published_at=PUBLISHED,
    )
    fields.update(overrides)
    return db.insert_article(conn, **fields)


def test_connect_creates_missing_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "test.sqlite"

    conn = db.connect(path)
    conn.close()

    assert path.exists()


def test_init_db_creates_articles_table(conn):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='articles'").fetchone()

    assert row is not None


def test_init_db_is_idempotent_and_keeps_data(conn):
    insert(conn)
    conn.commit()

    db.init_db(conn)
    db.init_db(conn)

    assert db.count_articles(conn) == {"ai": 1}


def test_to_utc_iso_formats_utc_datetime():
    assert db.to_utc_iso(datetime(2026, 10, 18, 14, 3, 7, 123456, tzinfo=timezone.utc)) == "2026-10-18T14:03:07+00:00"


def test_to_utc_iso_converts_other_timezone_to_utc():
    paris_summer = timezone(timedelta(hours=2))

    assert db.to_utc_iso(datetime(2026, 7, 1, 10, 0, tzinfo=paris_summer)) == "2026-07-01T08:00:00+00:00"


def test_to_utc_iso_rejects_naive_datetime():
    with pytest.raises(ValueError, match="naive"):
        db.to_utc_iso(datetime(2026, 10, 18, 14, 3))


def test_insert_article_returns_true_for_new_article(conn):
    assert insert(conn) is True


def test_insert_article_stores_all_fields(conn):
    fetched = datetime(2026, 11, 30, 13, 0, tzinfo=timezone.utc)
    insert(conn, summary="Short summary", text="Full text", fetched_at=fetched)

    row = conn.execute("SELECT * FROM articles").fetchone()

    assert (row["url"], row["content_hash"], row["topic"], row["source"], row["title"]) == (
        "https://example.com/a", "hash-a", "ai", "Outlet", "Title",
    )
    assert (row["summary"], row["text"]) == ("Short summary", "Full text")
    assert row["published_at"] == "2026-11-30T12:00:00+00:00"
    assert row["fetched_at"] == "2026-11-30T13:00:00+00:00"
    assert row["embedded"] == 0


def test_insert_article_returns_false_for_same_url(conn):
    insert(conn)

    assert insert(conn, content_hash="hash-other") is False
    assert db.count_articles(conn) == {"ai": 1}


def test_insert_article_returns_false_for_same_content_under_other_url(conn):
    insert(conn)

    assert insert(conn, url="https://mirror.example.org/a") is False
    assert db.count_articles(conn) == {"ai": 1}


def test_insert_article_rejects_naive_published_at(conn):
    with pytest.raises(ValueError):
        insert(conn, published_at=datetime(2026, 11, 30, 12, 0))


def test_url_exists(conn):
    insert(conn)

    assert db.url_exists(conn, "https://example.com/a") is True
    assert db.url_exists(conn, "https://example.com/b") is False


def test_content_exists(conn):
    insert(conn)

    assert db.content_exists(conn, "hash-a") is True
    assert db.content_exists(conn, "hash-b") is False


def test_count_articles_empty_db(conn):
    assert db.count_articles(conn) == {}


def test_count_articles_groups_by_topic(conn):
    insert(conn, url="https://e.com/1", content_hash="h1", topic="science")
    insert(conn, url="https://e.com/2", content_hash="h2", topic="ai")
    insert(conn, url="https://e.com/3", content_hash="h3", topic="science")

    assert db.count_articles(conn) == {"ai": 1, "science": 2}


# --- articles_to_embed ---------------------------------------------------------

def insert_many(conn, n, **overrides):
    """Insert n distinct articles; return their ids in insertion order."""
    for i in range(n):
        insert(conn, url=f"https://e.com/{i}", content_hash=f"h{i}", **overrides)
    return [row["id"] for row in conn.execute("SELECT id FROM articles ORDER BY id")]


def test_articles_to_embed_orders_by_id(conn):
    ids = insert_many(conn, 3)

    assert [row["id"] for row in db.articles_to_embed(conn)] == ids


def test_articles_to_embed_excludes_embedded_rows(conn):
    ids = insert_many(conn, 3)
    conn.execute("UPDATE articles SET embedded = 1 WHERE id = ?", (ids[1],))

    assert [row["id"] for row in db.articles_to_embed(conn)] == [ids[0], ids[2]]


def test_articles_to_embed_limit_returns_first_ids(conn):
    ids = insert_many(conn, 5)

    assert [row["id"] for row in db.articles_to_embed(conn, limit=2)] == ids[:2]


def test_articles_to_embed_limit_zero_returns_empty_list(conn):
    insert_many(conn, 3)

    assert db.articles_to_embed(conn, limit=0) == []


def test_articles_to_embed_returns_only_indexing_columns(conn):
    insert(conn, summary="Short summary", text="Full text")

    row = db.articles_to_embed(conn)[0]

    assert row.keys() == ["id", "title", "text", "summary", "topic", "source", "published_at"]
    assert (row["text"], row["summary"]) == ("Full text", "Short summary")
    with pytest.raises(IndexError):
        row["url"]


def test_articles_to_embed_empty_db(conn):
    assert db.articles_to_embed(conn) == []


# --- mark_embedded -------------------------------------------------------------

def embedded_flags(conn):
    return {row["id"]: row["embedded"] for row in conn.execute("SELECT id, embedded FROM articles")}


def test_mark_embedded_sets_flag_only_for_given_ids(conn):
    ids = insert_many(conn, 3)

    db.mark_embedded(conn, [ids[0], ids[2]])

    assert embedded_flags(conn) == {ids[0]: 1, ids[1]: 0, ids[2]: 1}


def test_mark_embedded_empty_list_is_noop(conn):
    ids = insert_many(conn, 2)

    db.mark_embedded(conn, [])

    assert embedded_flags(conn) == {ids[0]: 0, ids[1]: 0}


@pytest.mark.parametrize("make_iterable", [set, lambda ids: (i for i in ids), tuple], ids=["set", "generator", "tuple"])
def test_mark_embedded_accepts_any_iterable(conn, make_iterable):
    ids = insert_many(conn, 3)

    db.mark_embedded(conn, make_iterable(ids[:2]))

    assert embedded_flags(conn) == {ids[0]: 1, ids[1]: 1, ids[2]: 0}


def test_mark_embedded_ignores_unknown_ids(conn):
    ids = insert_many(conn, 1)

    db.mark_embedded(conn, [ids[0], 9999])

    assert embedded_flags(conn) == {ids[0]: 1}


def test_mark_embedded_does_not_commit(tmp_path):
    path = tmp_path / "commit.sqlite"
    writer = db.connect(path)
    db.init_db(writer)
    ids = insert_many(writer, 1)
    writer.commit()
    reader = db.connect(path)
    try:
        db.mark_embedded(writer, ids)
        assert reader.execute("SELECT embedded FROM articles").fetchone()["embedded"] == 0

        writer.commit()
        assert reader.execute("SELECT embedded FROM articles").fetchone()["embedded"] == 1
    finally:
        reader.close()
        writer.close()


# --- articles_in_window --------------------------------------------------------

SINCE = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def test_articles_in_window_includes_article_exactly_at_since(conn):
    insert(conn, url="https://e.com/at", content_hash="h-at", published_at=SINCE)
    insert(conn, url="https://e.com/before", content_hash="h-before", published_at=SINCE - timedelta(seconds=1))

    rows = db.articles_in_window(conn, "ai", SINCE)

    assert [row["url"] for row in rows] == ["https://e.com/at"]


def test_articles_in_window_excludes_other_topics(conn):
    insert(conn, url="https://e.com/ai", content_hash="h1", topic="ai", published_at=SINCE)
    insert(conn, url="https://e.com/sci", content_hash="h2", topic="science", published_at=SINCE)

    rows = db.articles_in_window(conn, "ai", SINCE)

    assert [row["url"] for row in rows] == ["https://e.com/ai"]


def test_articles_in_window_orders_by_published_at_ascending(conn):
    # inserted out of chronological order so id order != published order
    for hours in (3, 1, 2):
        insert(conn, url=f"https://e.com/{hours}", content_hash=f"h{hours}", published_at=SINCE + timedelta(hours=hours))

    rows = db.articles_in_window(conn, "ai", SINCE)

    assert [row["url"] for row in rows] == ["https://e.com/1", "https://e.com/2", "https://e.com/3"]


def test_articles_in_window_converts_non_utc_since(conn):
    """02:00+02:00 is 00:00 UTC, so the boundary must match SINCE exactly."""
    insert(conn, url="https://e.com/at", content_hash="h-at", published_at=SINCE)
    insert(conn, url="https://e.com/before", content_hash="h-before", published_at=SINCE - timedelta(seconds=1))
    since_plus2 = datetime(2026, 12, 1, 2, 0, tzinfo=timezone(timedelta(hours=2)))

    rows = db.articles_in_window(conn, "ai", since_plus2)

    assert [row["url"] for row in rows] == ["https://e.com/at"]


def test_articles_in_window_rejects_naive_since(conn):
    with pytest.raises(ValueError, match="naive"):
        db.articles_in_window(conn, "ai", datetime(2026, 12, 1, 0, 0))


# --- get_articles --------------------------------------------------------------

def test_get_articles_returns_rows_in_order_of_ids(conn):
    ids = insert_many(conn, 3)
    wanted = [ids[2], ids[0], ids[1]]

    assert [row["id"] for row in db.get_articles(conn, wanted)] == wanted


def test_get_articles_returns_full_rows(conn):
    insert(conn, summary="Sum", text="Body")

    (row,) = db.get_articles(conn, [1])

    assert (row["url"], row["title"], row["summary"], row["text"]) == ("https://example.com/a", "Title", "Sum", "Body")


def test_get_articles_skips_unknown_ids(conn):
    ids = insert_many(conn, 2)

    rows = db.get_articles(conn, [9999, ids[1], 12345, ids[0]])

    assert [row["id"] for row in rows] == [ids[1], ids[0]]


@pytest.mark.parametrize("ids", [[], (), (i for i in ())], ids=["list", "tuple", "generator"])
def test_get_articles_empty_input_returns_empty_list(conn, ids):
    insert_many(conn, 2)

    assert db.get_articles(conn, ids) == []


def test_get_articles_accepts_generator(conn):
    ids = insert_many(conn, 3)

    rows = db.get_articles(conn, (i for i in reversed(ids)))

    assert [row["id"] for row in rows] == list(reversed(ids))


def test_get_articles_only_unknown_ids_returns_empty_list(conn):
    insert_many(conn, 1)

    assert db.get_articles(conn, [500, 501]) == []


# --- reset_embedded / count_embedded -------------------------------------------

def test_reset_embedded_clears_every_flag(conn):
    ids = insert_many(conn, 3)
    db.mark_embedded(conn, ids[:2])

    db.reset_embedded(conn)

    assert set(embedded_flags(conn).values()) == {0}


def test_reset_embedded_returns_number_of_rows(conn):
    ids = insert_many(conn, 3)
    db.mark_embedded(conn, ids[:1])

    assert db.reset_embedded(conn) == 3


def test_reset_embedded_empty_db_returns_zero(conn):
    assert db.reset_embedded(conn) == 0


def test_reset_embedded_does_not_commit(tmp_path):
    path = tmp_path / "commit.sqlite"
    writer = db.connect(path)
    db.init_db(writer)
    ids = insert_many(writer, 1)
    db.mark_embedded(writer, ids)
    writer.commit()
    reader = db.connect(path)
    try:
        db.reset_embedded(writer)
        assert reader.execute("SELECT embedded FROM articles").fetchone()["embedded"] == 1

        writer.commit()
        assert reader.execute("SELECT embedded FROM articles").fetchone()["embedded"] == 0
    finally:
        reader.close()
        writer.close()


def test_count_embedded_empty_db(conn):
    assert db.count_embedded(conn) == 0


def test_count_embedded_counts_only_flagged_rows(conn):
    ids = insert_many(conn, 4)
    db.mark_embedded(conn, [ids[0], ids[3]])

    assert db.count_embedded(conn) == 2


def test_count_embedded_is_zero_after_reset(conn):
    ids = insert_many(conn, 2)
    db.mark_embedded(conn, ids)

    db.reset_embedded(conn)

    assert db.count_embedded(conn) == 0


# --- digests (Milestone 3) -------------------------------------------------------


def add_articles(conn, n):
    """Insert ``n`` articles and return their ids."""
    for i in range(n):
        insert(conn, url=f"https://example.com/{i}", content_hash=f"hash-{i}")
    conn.commit()
    return [row["id"] for row in conn.execute("SELECT id FROM articles ORDER BY id")]


def new_digest(conn, topic="ai", created_at=PUBLISHED, model="gemini-test"):
    return db.insert_digest(conn, topic=topic, created_at=created_at, model=model)


def new_story(conn, digest_id, rank=1, article_ids=(), cited_ids=(), **overrides):
    fields = dict(
        digest_id=digest_id, rank=rank, headline=f"H{rank}", summary=f"S{rank}",
        agreements=[], differences=[], article_ids=list(article_ids), cited_ids=list(cited_ids),
    )
    fields.update(overrides)
    return db.insert_digest_story(conn, **fields)


@pytest.mark.parametrize("table", ["digests", "digest_stories", "digest_story_articles"])
def test_init_db_creates_digest_tables(conn, table):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()

    assert row is not None


def test_insert_digest_returns_id_and_stores_utc(conn):
    paris = timezone(timedelta(hours=1))

    digest_id = new_digest(conn, created_at=datetime(2026, 12, 8, 8, 0, tzinfo=paris))

    row = conn.execute("SELECT * FROM digests WHERE id = ?", (digest_id,)).fetchone()
    assert (row["topic"], row["created_at"], row["model"]) == ("ai", "2026-12-08T07:00:00+00:00", "gemini-test")


def test_insert_digest_rejects_naive_datetime(conn):
    with pytest.raises(ValueError, match="naive"):
        new_digest(conn, created_at=datetime(2026, 12, 8))


def test_insert_digest_does_not_commit(tmp_path):
    path = tmp_path / "test.sqlite"
    writer = db.connect(path)
    db.init_db(writer)
    reader = db.connect(path)
    try:
        new_digest(writer)

        assert reader.execute("SELECT COUNT(*) FROM digests").fetchone()[0] == 0
    finally:
        writer.close()
        reader.close()


def test_insert_digest_story_links_articles_with_cited_flag(conn):
    a, b, c = add_articles(conn, 3)
    story_id = new_story(conn, new_digest(conn), article_ids=[c, a, b], cited_ids=[a])

    links = conn.execute(
        "SELECT article_id, cited FROM digest_story_articles WHERE story_id = ? ORDER BY rowid", (story_id,)
    ).fetchall()

    assert [tuple(r) for r in links] == [(c, 0), (a, 1), (b, 0)]


def test_insert_digest_story_stores_bullets_as_json(conn):
    story_id = new_story(conn, new_digest(conn), agreements=("one", "two"), differences=["é ünïcode"])

    row = conn.execute("SELECT * FROM digest_stories WHERE id = ?", (story_id,)).fetchone()

    assert json.loads(row["agreements_json"]) == ["one", "two"]
    assert json.loads(row["differences_json"]) == ["é ünïcode"]


def test_insert_digest_story_ignores_duplicate_article_ids(conn):
    a, b = add_articles(conn, 2)
    story_id = new_story(conn, new_digest(conn), article_ids=[a, b, a], cited_ids=[a])

    count = conn.execute("SELECT COUNT(*) FROM digest_story_articles WHERE story_id = ?", (story_id,)).fetchone()[0]

    assert count == 2


def test_insert_digest_story_cited_id_outside_cluster_is_not_linked(conn):
    a, b = add_articles(conn, 2)
    story_id = new_story(conn, new_digest(conn), article_ids=[a], cited_ids=[a, b])

    linked = [r[0] for r in conn.execute("SELECT article_id FROM digest_story_articles WHERE story_id = ?", (story_id,))]

    assert linked == [a]


def test_insert_digest_story_accepts_generator_of_cited_ids(conn):
    a, b = add_articles(conn, 2)
    story_id = new_story(conn, new_digest(conn), article_ids=[a, b], cited_ids=(i for i in [b]))

    cited = [r[0] for r in conn.execute(
        "SELECT article_id FROM digest_story_articles WHERE story_id = ? AND cited = 1", (story_id,)
    )]

    assert cited == [b]


def test_insert_digest_story_duplicate_rank_rejected(conn):
    digest_id = new_digest(conn)
    new_story(conn, digest_id, rank=1)

    with pytest.raises(sqlite3.IntegrityError):
        new_story(conn, digest_id, rank=1)


def test_insert_digest_story_unknown_digest_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        new_story(conn, 12345)


def test_insert_digest_story_unknown_article_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        new_story(conn, new_digest(conn), article_ids=[9999])


def test_deleting_digest_cascades_to_stories_and_links(conn):
    (a,) = add_articles(conn, 1)
    digest_id = new_digest(conn)
    new_story(conn, digest_id, article_ids=[a], cited_ids=[a])

    conn.execute("DELETE FROM digests WHERE id = ?", (digest_id,))

    assert conn.execute("SELECT COUNT(*) FROM digest_stories").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM digest_story_articles").fetchone()[0] == 0


def test_deleting_article_removes_its_story_links(conn):
    a, b = add_articles(conn, 2)
    new_story(conn, new_digest(conn), article_ids=[a, b], cited_ids=[a, b])

    conn.execute("DELETE FROM articles WHERE id = ?", (a,))

    assert [r[0] for r in conn.execute("SELECT article_id FROM digest_story_articles")] == [b]


def test_get_latest_digest_none_when_empty(conn):
    assert db.get_latest_digest(conn, "ai") is None


def test_get_latest_digest_reads_back_header_and_stories(conn):
    a, b, c = add_articles(conn, 3)
    digest_id = new_digest(conn)
    new_story(conn, digest_id, rank=2, article_ids=[c], cited_ids=[c])
    new_story(conn, digest_id, rank=1, article_ids=[b, a], cited_ids=[a], agreements=["x"])

    stored = db.get_latest_digest(conn, "ai")

    assert isinstance(stored, db.StoredDigest)
    assert (stored.id, stored.topic, stored.model) == (digest_id, "ai", "gemini-test")
    assert stored.created_at == PUBLISHED
    assert stored.created_at.tzinfo is not None
    assert [s.rank for s in stored.stories] == [1, 2]  # rank order, not insert order
    first = stored.stories[0]
    assert isinstance(first, db.StoredStory)
    assert (first.headline, first.summary, first.agreements, first.differences) == ("H1", "S1", ("x",), ())
    assert first.article_ids == (b, a)
    assert first.cited_ids == (a,)


def test_get_latest_digest_story_without_articles_has_empty_tuples(conn):
    new_story(conn, new_digest(conn))

    (story,) = db.get_latest_digest(conn, "ai").stories

    assert story.article_ids == ()
    assert story.cited_ids == ()


def test_get_latest_digest_without_stories(conn):
    new_digest(conn)

    assert db.get_latest_digest(conn, "ai").stories == ()


def test_get_latest_digest_picks_newest_created_at_not_newest_id(conn):
    newer = new_digest(conn, created_at=PUBLISHED + timedelta(hours=1), model="newer")
    new_digest(conn, created_at=PUBLISHED, model="older")

    assert db.get_latest_digest(conn, "ai").id == newer


def test_get_latest_digest_only_reads_that_digests_stories(conn):
    old = new_digest(conn, created_at=PUBLISHED - timedelta(days=1))
    new_story(conn, old, headline="old story")
    new = new_digest(conn)
    new_story(conn, new, headline="new story")

    stories = db.get_latest_digest(conn, "ai").stories

    assert [s.headline for s in stories] == ["new story"]


def test_articles_in_window_ties_on_published_at_ordered_by_id(conn):
    """Equal published_at: id breaks the tie, so clustering input order is deterministic."""
    for i in range(4):
        insert(conn, url=f"https://e.com/tie{i}", content_hash=f"tie{i}", published_at=SINCE + timedelta(hours=1))
    insert(conn, url="https://e.com/early", content_hash="early", published_at=SINCE)

    rows = db.articles_in_window(conn, "ai", SINCE)

    assert rows[0]["url"] == "https://e.com/early"
    tied = [row["id"] for row in rows[1:]]
    assert tied == sorted(tied)
    assert len(tied) == 4


# --- local days and Telegram story messages (Milestone 4) ------------------------

from datetime import date  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

PARIS = ZoneInfo("Europe/Paris")
UTC = timezone.utc


def utc(*args):
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    "day, start, end, hours",
    [
        (date(2026, 12, 14), utc(2026, 12, 13, 23), utc(2026, 12, 14, 23), 24),  # winter, UTC+1
        (date(2026, 7, 14), utc(2026, 7, 13, 22), utc(2026, 7, 14, 22), 24),  # summer, UTC+2
        (date(2026, 3, 29), utc(2026, 3, 28, 23), utc(2026, 3, 29, 22), 23),  # clocks go forward
        (date(2026, 10, 25), utc(2026, 10, 24, 22), utc(2026, 10, 25, 23), 25),  # clocks go back
    ],
)
def test_local_day_bounds_paris(day, start, end, hours):
    bounds = db.local_day_bounds(day, PARIS)

    assert bounds == (start, end)
    assert bounds[1] - bounds[0] == timedelta(hours=hours)
    assert all(b.utcoffset() == timedelta(0) for b in bounds)


def test_local_day_bounds_utc_is_plain_midnights():
    assert db.local_day_bounds(date(2026, 12, 14), UTC) == (utc(2026, 12, 14), utc(2026, 12, 15))


def test_local_day_bounds_consecutive_days_touch():
    _, end = db.local_day_bounds(date(2026, 10, 25), PARIS)
    start, _ = db.local_day_bounds(date(2026, 10, 26), PARIS)

    assert end == start


def test_init_db_creates_story_messages_table(conn):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='story_messages'").fetchone()

    assert row is not None


@pytest.mark.parametrize(
    "created_at, expected_day",
    [
        (utc(2026, 12, 13, 23, 30), date(2026, 12, 14)),  # 00:30 in Paris: already the 14th there
        (utc(2026, 12, 13, 23, 0), date(2026, 12, 14)),  # exactly local midnight: start is inclusive
        (utc(2026, 12, 13, 22, 59, 59), date(2026, 12, 13)),  # 23:59:59 in Paris
        (utc(2026, 12, 14, 22, 59, 59), date(2026, 12, 14)),
    ],
)
def test_get_digest_for_day_uses_local_calendar_day(conn, created_at, expected_day):
    digest_id = new_digest(conn, created_at=created_at)

    assert db.get_digest_for_day(conn, "ai", expected_day, PARIS).id == digest_id
    other = expected_day + timedelta(days=1 if expected_day == date(2026, 12, 13) else -1)
    assert db.get_digest_for_day(conn, "ai", other, PARIS) is None


def test_get_digest_for_day_end_is_exclusive(conn):
    new_digest(conn, created_at=utc(2026, 12, 14, 23, 0))  # 00:00 on the 15th in Paris

    assert db.get_digest_for_day(conn, "ai", date(2026, 12, 14), PARIS) is None


def test_get_digest_for_day_latest_of_the_day_wins(conn):
    new_digest(conn, created_at=utc(2026, 12, 14, 7), model="morning")
    new_digest(conn, created_at=utc(2026, 12, 14, 18), model="evening")
    new_digest(conn, created_at=utc(2026, 12, 15, 7), model="tomorrow")

    assert db.get_digest_for_day(conn, "ai", date(2026, 12, 14), PARIS).model == "evening"


def test_get_digest_for_day_filters_topic(conn):
    new_digest(conn, topic="science", created_at=utc(2026, 12, 14, 9))

    assert db.get_digest_for_day(conn, "ai", date(2026, 12, 14), PARIS) is None


def test_get_digest_for_day_loads_stories(conn):
    a, b = add_articles(conn, 2)
    digest_id = new_digest(conn, created_at=utc(2026, 12, 14, 9))
    new_story(conn, digest_id, rank=1, article_ids=[a, b], cited_ids=[b], agreements=["x"])

    (story,) = db.get_digest_for_day(conn, "ai", date(2026, 12, 14), PARIS).stories

    assert (story.headline, story.article_ids, story.cited_ids, story.agreements) == ("H1", (a, b), (b,), ("x",))


def test_get_digest_for_day_on_dst_day_covers_25_hours(conn):
    last_hour = new_digest(conn, created_at=utc(2026, 10, 25, 22, 30))  # 23:30 in Paris (UTC+1)

    assert db.get_digest_for_day(conn, "ai", date(2026, 10, 25), PARIS).id == last_hour


def test_get_latest_digest_ignores_the_day(conn):
    """The refactor kept get_latest_digest: newest overall, even if it isn't today's."""
    old = new_digest(conn, created_at=utc(2026, 12, 1, 9))

    assert db.get_latest_digest(conn, "ai").id == old
    assert db.get_digest_for_day(conn, "ai", date(2026, 12, 14), PARIS) is None


def story_with_message(conn, *, chat_id=42, message_id=7, created_at=PUBLISHED):
    """A digest with one 3-article story (2 cited) shown by one recorded message."""
    a, b, c = add_articles(conn, 3)
    digest_id = new_digest(conn, topic="science", created_at=created_at)
    story_id = new_story(conn, digest_id, article_ids=[c, a, b], cited_ids=[a, b])
    db.save_story_message(conn, chat_id=chat_id, message_id=message_id, story_id=story_id, sent_at=PUBLISHED)
    conn.commit()
    return digest_id, story_id, (a, b, c)


def test_story_message_round_trip(conn):
    digest_id, story_id, (a, b, c) = story_with_message(conn)

    sent = db.get_story_for_message(conn, 42, 7)

    assert isinstance(sent, db.SentStory)
    assert (sent.chat_id, sent.message_id, sent.topic, sent.digest_id) == (42, 7, "science", digest_id)
    assert sent.digest_created_at == PUBLISHED
    assert sent.story.id == story_id
    assert sent.story.article_ids == (c, a, b)  # the whole cluster, in cluster order
    assert sent.story.cited_ids == (a, b)


def test_get_story_for_message_picks_the_right_story_of_a_digest(conn):
    a, b = add_articles(conn, 2)
    digest_id = new_digest(conn)
    first = new_story(conn, digest_id, rank=1, article_ids=[a], cited_ids=[a])
    second = new_story(conn, digest_id, rank=2, article_ids=[b], cited_ids=[b])
    db.save_story_message(conn, chat_id=1, message_id=10, story_id=first, sent_at=PUBLISHED)
    db.save_story_message(conn, chat_id=1, message_id=11, story_id=second, sent_at=PUBLISHED)

    assert db.get_story_for_message(conn, 1, 11).story.headline == "H2"
    assert db.get_story_for_message(conn, 1, 10).story.headline == "H1"


def test_get_story_for_message_unknown_is_none(conn):
    story_with_message(conn)

    assert db.get_story_for_message(conn, 42, 999) is None


def test_get_story_for_message_is_scoped_to_the_chat(conn):
    story_with_message(conn, chat_id=42, message_id=7)

    assert db.get_story_for_message(conn, 43, 7) is None


def test_save_story_message_stores_sent_at_as_utc(conn):
    _, story_id, _ = story_with_message(conn)
    paris_time = datetime(2026, 12, 14, 9, 0, tzinfo=PARIS)

    db.save_story_message(conn, chat_id=1, message_id=1, story_id=story_id, sent_at=paris_time)

    row = conn.execute("SELECT sent_at FROM story_messages WHERE chat_id = 1").fetchone()
    assert row["sent_at"] == "2026-12-14T08:00:00+00:00"


def test_save_story_message_rejects_naive_datetime(conn):
    _, story_id, _ = story_with_message(conn)

    with pytest.raises(ValueError):
        db.save_story_message(conn, chat_id=1, message_id=1, story_id=story_id, sent_at=datetime(2026, 1, 1))


def test_save_story_message_same_message_again_replaces(conn):
    _, story_id, _ = story_with_message(conn, chat_id=42, message_id=7)
    other = new_story(conn, new_digest(conn), headline="other")

    db.save_story_message(conn, chat_id=42, message_id=7, story_id=other, sent_at=PUBLISHED)

    assert conn.execute("SELECT COUNT(*) FROM story_messages").fetchone()[0] == 1
    assert db.get_story_for_message(conn, 42, 7).story.id == other


def test_save_story_message_unknown_story_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        db.save_story_message(conn, chat_id=1, message_id=1, story_id=999, sent_at=PUBLISHED)


def test_save_story_message_does_not_commit(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = db.connect(path)
    db.init_db(conn)
    _, story_id, _ = story_with_message(conn)
    db.save_story_message(conn, chat_id=1, message_id=99, story_id=story_id, sent_at=PUBLISHED)
    other = db.connect(path)
    try:
        assert db.get_story_for_message(other, 1, 99) is None
    finally:
        other.close()
        conn.close()


def test_deleting_digest_cascades_to_story_messages(conn):
    digest_id, _, _ = story_with_message(conn)

    with conn:
        conn.execute("DELETE FROM digests WHERE id = ?", (digest_id,))

    assert conn.execute("SELECT COUNT(*) FROM story_messages").fetchone()[0] == 0
    assert db.get_story_for_message(conn, 42, 7) is None


# --- chat_turns (Milestone 4 step 2) ------------------------------------------------


def turn(conn, story_id, role="user", text="q", *, chat_id=42, message_id=None, created_at=PUBLISHED):
    return db.add_chat_turn(conn, chat_id=chat_id, story_id=story_id, role=role, text=text,
                            created_at=created_at, message_id=message_id)


def test_init_db_creates_chat_turns_table(conn):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chat_turns'").fetchone()

    assert row is not None


def test_add_chat_turn_round_trip(conn):
    _, story_id, _ = story_with_message(conn)
    paris_time = datetime(2026, 12, 14, 9, 0, tzinfo=PARIS)

    turn_id = turn(conn, story_id, "assistant", "An answer.", message_id=1001, created_at=paris_time)

    assert isinstance(turn_id, int)
    (only,) = db.get_chat_turns(conn, 42, story_id, 10)
    assert only == db.ChatTurn(role="assistant", text="An answer.", created_at=paris_time, message_id=1001)
    assert only.created_at.utcoffset() == timedelta(0)  # stored and read back as UTC


@pytest.mark.parametrize("role", ["system", "User", "", "bot"])
def test_add_chat_turn_rejects_unknown_role(conn, role):
    _, story_id, _ = story_with_message(conn)

    with pytest.raises(ValueError, match="role"):
        turn(conn, story_id, role)
    assert conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_add_chat_turn_unknown_story_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        turn(conn, 999)


def test_add_chat_turn_rejects_naive_datetime(conn):
    _, story_id, _ = story_with_message(conn)

    with pytest.raises(ValueError):
        turn(conn, story_id, created_at=datetime(2026, 1, 1))


def test_add_chat_turn_does_not_commit(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = db.connect(path)
    db.init_db(conn)
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id)
    other = db.connect(path)
    try:
        assert db.get_chat_turns(other, 42, story_id, 10) == []
    finally:
        other.close()
        conn.close()


def test_get_chat_turns_returns_latest_n_oldest_first(conn):
    _, story_id, _ = story_with_message(conn)
    for i in range(5):
        turn(conn, story_id, "user" if i % 2 == 0 else "assistant", f"t{i}")

    turns = db.get_chat_turns(conn, 42, story_id, 3)

    assert [t.text for t in turns] == ["t2", "t3", "t4"]
    assert [t.role for t in turns] == ["user", "assistant", "user"]


def test_get_chat_turns_orders_by_insertion_not_timestamp(conn):
    """A question and its answer share a second; insertion order is the reading order."""
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id, "user", "question", created_at=PUBLISHED + timedelta(seconds=5))
    turn(conn, story_id, "assistant", "answer", created_at=PUBLISHED)

    assert [t.text for t in db.get_chat_turns(conn, 42, story_id, 10)] == ["question", "answer"]


@pytest.mark.parametrize("limit", [0, -1])
def test_get_chat_turns_non_positive_limit_is_empty(conn, limit):
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id)

    assert db.get_chat_turns(conn, 42, story_id, limit) == []


def test_get_chat_turns_scoped_by_chat_and_story(conn):
    _, story_id, _ = story_with_message(conn)
    other_story = new_story(conn, new_digest(conn), headline="other")
    turn(conn, story_id, text="mine", chat_id=42)
    turn(conn, story_id, text="other chat", chat_id=43)
    turn(conn, other_story, text="other story", chat_id=42)

    assert [t.text for t in db.get_chat_turns(conn, 42, story_id, 10)] == ["mine"]
    assert [t.text for t in db.get_chat_turns(conn, 43, story_id, 10)] == ["other chat"]
    assert [t.text for t in db.get_chat_turns(conn, 42, other_story, 10)] == ["other story"]


def test_deleting_digest_cascades_to_chat_turns(conn):
    digest_id, story_id, _ = story_with_message(conn)
    turn(conn, story_id, "user", "q")
    turn(conn, story_id, "assistant", "a")
    conn.commit()

    with conn:
        conn.execute("DELETE FROM digests WHERE id = ?", (digest_id,))

    assert conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_answer_message_mapped_like_a_story_message_resolves_to_the_same_story(conn):
    """The bot maps its chat answers in story_messages: a reply to an answer finds the story."""
    _, story_id, (a, b, c) = story_with_message(conn, chat_id=42, message_id=7)
    db.save_story_message(conn, chat_id=42, message_id=1001, story_id=story_id, sent_at=PUBLISHED)
    db.save_story_message(conn, chat_id=42, message_id=1002, story_id=story_id, sent_at=PUBLISHED)

    original = db.get_story_for_message(conn, 42, 7)
    for answer_message in (1001, 1002):
        found = db.get_story_for_message(conn, 42, answer_message)
        assert found.story == original.story
        assert (found.topic, found.digest_id) == (original.topic, original.digest_id)


# --- get_latest_discussed_story (plain-text follow-ups) ----------------------------------


def test_get_latest_discussed_story_none_without_turns(conn):
    story_with_message(conn)

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED - timedelta(days=1)) is None


def test_get_latest_discussed_story_returns_the_story_of_the_latest_turn(conn):
    digest_id, story_id, (a, b, c) = story_with_message(conn)
    turn(conn, story_id, "user", "q", message_id=501)
    turn(conn, story_id, "assistant", "a", message_id=1001)

    sent = db.get_latest_discussed_story(conn, 42, since=PUBLISHED - timedelta(minutes=30))

    assert isinstance(sent, db.SentStory)
    assert (sent.chat_id, sent.message_id, sent.topic, sent.digest_id) == (42, 1001, "science", digest_id)
    assert sent.story.id == story_id
    assert sent.story.article_ids == (c, a, b)
    assert sent.digest_created_at == PUBLISHED


def test_get_latest_discussed_story_message_id_may_be_none(conn):
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id, "assistant", "a", message_id=None)

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED).message_id is None


@pytest.mark.parametrize(
    "turn_offset, expected_found",
    [
        (timedelta(0), True),  # exactly at since: included
        (timedelta(seconds=1), True),
        (-timedelta(seconds=1), False),  # one second before since
        (-timedelta(days=1), False),
    ],
)
def test_get_latest_discussed_story_window_boundary(conn, turn_offset, expected_found):
    _, story_id, _ = story_with_message(conn)
    since = PUBLISHED
    turn(conn, story_id, created_at=since + turn_offset)

    assert (db.get_latest_discussed_story(conn, 42, since=since) is not None) is expected_found


def test_get_latest_discussed_story_since_in_another_timezone(conn):
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id, created_at=datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc))

    since_paris = datetime(2026, 12, 14, 10, 0, tzinfo=PARIS)  # == 09:00 UTC
    assert db.get_latest_discussed_story(conn, 42, since=since_paris) is not None
    assert db.get_latest_discussed_story(conn, 42, since=since_paris + timedelta(seconds=1)) is None


def test_get_latest_discussed_story_only_the_latest_turn_counts(conn):
    """The latest conversation wins over an older one, both inside the window."""
    _, old_story, _ = story_with_message(conn)
    new_story_id = new_story(conn, new_digest(conn), headline="newer")
    turn(conn, old_story, created_at=PUBLISHED + timedelta(minutes=10))
    turn(conn, new_story_id, created_at=PUBLISHED + timedelta(minutes=20))

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED).story.id == new_story_id


def test_get_latest_discussed_story_latest_by_id_not_timestamp(conn):
    _, first, _ = story_with_message(conn)
    second = new_story(conn, new_digest(conn), headline="second")
    turn(conn, first, created_at=PUBLISHED + timedelta(minutes=5))
    turn(conn, second, created_at=PUBLISHED)  # inserted last, earlier timestamp

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED).story.id == second


def test_get_latest_discussed_story_latest_turn_too_old_gives_none_even_if_older_turns_differ(conn):
    _, first, _ = story_with_message(conn)
    second = new_story(conn, new_digest(conn), headline="second")
    turn(conn, first, created_at=PUBLISHED + timedelta(hours=1))
    turn(conn, second, created_at=PUBLISHED)  # latest turn (by id), outside the window

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED + timedelta(minutes=30)) is None


def test_get_latest_discussed_story_ignores_other_chats(conn):
    _, story_id, _ = story_with_message(conn)
    turn(conn, story_id, chat_id=43)

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED) is None
    assert db.get_latest_discussed_story(conn, 43, since=PUBLISHED).chat_id == 43


def test_get_latest_discussed_story_gone_after_digest_delete(conn):
    digest_id, story_id, _ = story_with_message(conn)
    turn(conn, story_id)
    conn.commit()

    with conn:
        conn.execute("DELETE FROM digests WHERE id = ?", (digest_id,))

    assert db.get_latest_discussed_story(conn, 42, since=PUBLISHED) is None


def test_get_story_for_message_after_refactor_matches_latest_discussed_story(conn):
    """Both lookups share _sent_story: same story, each with its own message id."""
    _, story_id, _ = story_with_message(conn, chat_id=42, message_id=7)
    turn(conn, story_id, message_id=900)

    by_message = db.get_story_for_message(conn, 42, 7)
    by_turn = db.get_latest_discussed_story(conn, 42, since=PUBLISHED)

    assert by_message.story == by_turn.story
    assert (by_message.message_id, by_turn.message_id) == (7, 900)
    assert (by_message.topic, by_message.digest_id, by_message.digest_created_at) == (
        by_turn.topic, by_turn.digest_id, by_turn.digest_created_at)


# --- users (Milestone 6) ---------------------------------------------------------------

T0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def user_row(conn, chat_id):
    return conn.execute("SELECT * FROM users WHERE chat_id = ?", (chat_id,)).fetchone()


def test_init_db_creates_users_table(conn):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'").fetchone()

    assert row is not None


def test_upsert_user_seen_creates_a_user_with_defaults(conn):
    created = db.upsert_user_seen(conn, 5, T0)

    assert created is True
    user = db.get_user(conn, 5)
    assert user == db.User(chat_id=5, created_at=T0, last_seen_at=T0, topics=None, active=True, is_admin=False)


def test_upsert_user_seen_existing_user_refreshes_last_seen_only(conn):
    db.upsert_user_seen(conn, 5, T0)
    later = T0 + timedelta(hours=3)

    created = db.upsert_user_seen(conn, 5, later)

    assert created is False
    user = db.get_user(conn, 5)
    assert (user.created_at, user.last_seen_at) == (T0, later)
    assert db.count_users(conn) == 1


def test_upsert_user_seen_keeps_chosen_topics(conn):
    db.upsert_user_seen(conn, 5, T0)
    db.set_user_topics(conn, 5, ["ai"])

    db.upsert_user_seen(conn, 5, T0 + timedelta(minutes=30))

    assert db.get_user(conn, 5).topics == ("ai",)


def test_upsert_user_seen_reactivates_an_inactive_user(conn):
    db.upsert_user_seen(conn, 5, T0)
    db.set_user_active(conn, 5, False)

    db.upsert_user_seen(conn, 5, T0 + timedelta(hours=1))

    assert db.get_user(conn, 5).active is True


def test_upsert_user_seen_stores_the_admin_flag_on_creation(conn):
    db.upsert_user_seen(conn, 5, T0, is_admin=True)

    assert db.get_user(conn, 5).is_admin is True


@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
def test_upsert_user_seen_overwrites_the_admin_flag(conn, before, after):
    """The config's admin list is the truth: a removed admin loses the flag on their next visit."""
    db.upsert_user_seen(conn, 5, T0, is_admin=before)

    db.upsert_user_seen(conn, 5, T0 + timedelta(minutes=1), is_admin=after)

    assert db.get_user(conn, 5).is_admin is after


def test_upsert_user_seen_stores_utc(conn):
    paris = datetime(2026, 12, 15, 9, 0, tzinfo=ZoneInfo("Europe/Paris"))

    db.upsert_user_seen(conn, 5, paris)

    assert user_row(conn, 5)["created_at"] == "2026-12-15T08:00:00+00:00"


def test_upsert_user_seen_does_not_commit(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = db.connect(path)
    db.init_db(conn)
    db.upsert_user_seen(conn, 5, T0)
    other = db.connect(path)
    try:
        assert db.get_user(other, 5) is None
    finally:
        other.close()
        conn.close()


def test_get_user_unknown_chat_is_none(conn):
    assert db.get_user(conn, 999) is None


def test_count_users_empty_db(conn):
    assert db.count_users(conn) == 0
    assert db.count_users(conn, active_only=True) == 0


def test_count_users_active_only_skips_inactive(conn):
    for chat_id in (1, 2, 3):
        db.upsert_user_seen(conn, chat_id, T0)
    db.set_user_active(conn, 2, False)

    assert db.count_users(conn) == 3
    assert db.count_users(conn, active_only=True) == 2


def test_list_users_oldest_registration_first(conn):
    db.upsert_user_seen(conn, 3, T0 + timedelta(hours=2))
    db.upsert_user_seen(conn, 1, T0 + timedelta(hours=1))
    db.upsert_user_seen(conn, 2, T0 + timedelta(hours=1))  # same time as 1: chat id breaks the tie

    assert [u.chat_id for u in db.list_users(conn)] == [1, 2, 3]


def test_list_users_active_only(conn):
    for chat_id in (1, 2, 3):
        db.upsert_user_seen(conn, chat_id, T0)
    db.set_user_active(conn, 2, False)

    assert [u.chat_id for u in db.list_users(conn, active_only=True)] == [1, 3]
    assert [u.chat_id for u in db.list_users(conn)] == [1, 2, 3]


def test_list_users_empty_db(conn):
    assert db.list_users(conn) == []


def test_set_user_topics_json_round_trip(conn):
    db.upsert_user_seen(conn, 5, T0)

    assert db.set_user_topics(conn, 5, ["science", "ai"]) is True

    assert user_row(conn, 5)["topics"] == '["science", "ai"]'
    assert db.get_user(conn, 5).topics == ("science", "ai")  # order kept


def test_set_user_topics_deduplicates_in_order(conn):
    db.upsert_user_seen(conn, 5, T0)

    db.set_user_topics(conn, 5, ["ai", "science", "ai"])

    assert db.get_user(conn, 5).topics == ("ai", "science")


def test_set_user_topics_none_resets_to_null(conn):
    db.upsert_user_seen(conn, 5, T0)
    db.set_user_topics(conn, 5, ["ai"])

    db.set_user_topics(conn, 5, None)

    assert user_row(conn, 5)["topics"] is None
    assert db.get_user(conn, 5).topics is None


def test_set_user_topics_empty_list_is_stored_as_empty(conn):
    db.upsert_user_seen(conn, 5, T0)

    db.set_user_topics(conn, 5, [])

    assert db.get_user(conn, 5).topics == ()


def test_set_user_topics_unknown_user_returns_false(conn):
    assert db.set_user_topics(conn, 999, ["ai"]) is False
    assert db.count_users(conn) == 0


@pytest.mark.parametrize("raw", ["not json", '{"ai": 1}', '"ai"', "42"])
def test_get_user_unreadable_topics_mean_defaults(conn, raw):
    """A hand-edited topics column that isn't a JSON list reads as None (the defaults), not a crash."""
    db.upsert_user_seen(conn, 5, T0)
    conn.execute("UPDATE users SET topics = ? WHERE chat_id = 5", (raw,))

    assert db.get_user(conn, 5).topics is None


def test_get_user_topics_skip_non_string_items(conn):
    db.upsert_user_seen(conn, 5, T0)
    conn.execute("UPDATE users SET topics = ? WHERE chat_id = 5", ('["ai", 3, null, "science"]',))

    assert db.get_user(conn, 5).topics == ("ai", "science")


@pytest.mark.parametrize("active", [False, True])
def test_set_user_active(conn, active):
    db.upsert_user_seen(conn, 5, T0)

    assert db.set_user_active(conn, 5, active) is True

    assert db.get_user(conn, 5).active is active


def test_set_user_active_unknown_user_returns_false(conn):
    assert db.set_user_active(conn, 999, False) is False


def admins(conn):
    return sorted(u.chat_id for u in db.list_users(conn) if u.is_admin)


def test_sync_admins_creates_missing_admins(conn):
    db.sync_admins(conn, [7, 8], T0)

    assert admins(conn) == [7, 8]
    user = db.get_user(conn, 7)
    assert (user.created_at, user.last_seen_at, user.active, user.topics) == (T0, T0, True, None)


def test_sync_admins_flags_an_existing_user_and_keeps_their_data(conn):
    db.upsert_user_seen(conn, 7, T0)
    db.set_user_topics(conn, 7, ["ai"])

    db.sync_admins(conn, [7], T0 + timedelta(days=1))

    user = db.get_user(conn, 7)
    assert user.is_admin is True
    assert (user.created_at, user.last_seen_at, user.topics) == (T0, T0, ("ai",))


def test_sync_admins_clears_the_flag_of_removed_admins(conn):
    db.sync_admins(conn, [7, 8], T0)

    db.sync_admins(conn, [8], T0)

    assert admins(conn) == [8]
    assert db.get_user(conn, 7) is not None  # still a user, just not an admin


def test_sync_admins_empty_list_clears_every_flag(conn):
    db.sync_admins(conn, [7], T0)

    db.sync_admins(conn, [], T0)

    assert admins(conn) == []


def test_sync_admins_accepts_duplicates_and_generators(conn):
    db.sync_admins(conn, (x for x in [7, 7, 8]), T0)

    assert admins(conn) == [7, 8]
    assert db.count_users(conn) == 2


def test_sync_admins_leaves_other_users_alone(conn):
    db.upsert_user_seen(conn, 1, T0)

    db.sync_admins(conn, [7], T0)

    assert db.get_user(conn, 1).is_admin is False


def history(conn):
    """A story to hang story_messages / chat_turns on; return its id."""
    _, story_id, _ = story_with_message(conn, chat_id=-500, message_id=1)  # a group chat: never a user
    return story_id


def test_register_known_chats_from_story_messages_and_chat_turns(conn):
    story_id = history(conn)
    db.save_story_message(conn, chat_id=1, message_id=10, story_id=story_id, sent_at=T0)
    turn(conn, story_id, chat_id=2, created_at=T0)

    assert db.register_known_chats(conn) == 2

    assert [u.chat_id for u in db.list_users(conn)] == [1, 2]


def test_register_known_chats_skips_group_chats(conn):
    story_id = history(conn)  # chat -500
    turn(conn, story_id, chat_id=-600)
    db.save_story_message(conn, chat_id=0, message_id=10, story_id=story_id, sent_at=T0)

    assert db.register_known_chats(conn) == 0
    assert db.count_users(conn) == 0


def test_register_known_chats_uses_first_and_last_dates_across_both_tables(conn):
    story_id = history(conn)
    first, middle, last = T0 - timedelta(days=5), T0 - timedelta(days=2), T0
    db.save_story_message(conn, chat_id=1, message_id=10, story_id=story_id, sent_at=middle)
    db.save_story_message(conn, chat_id=1, message_id=11, story_id=story_id, sent_at=last)
    turn(conn, story_id, chat_id=1, created_at=first)

    db.register_known_chats(conn)

    user = db.get_user(conn, 1)
    assert (user.created_at, user.last_seen_at) == (first, last)
    assert (user.active, user.is_admin, user.topics) == (True, False, None)


def test_register_known_chats_is_idempotent(conn):
    story_id = history(conn)
    db.save_story_message(conn, chat_id=1, message_id=10, story_id=story_id, sent_at=T0)

    assert db.register_known_chats(conn) == 1
    assert db.register_known_chats(conn) == 0
    assert db.count_users(conn) == 1


def test_register_known_chats_leaves_existing_users_untouched(conn):
    story_id = history(conn)
    db.upsert_user_seen(conn, 1, T0)
    db.set_user_topics(conn, 1, ["ai"])
    db.save_story_message(conn, chat_id=1, message_id=10, story_id=story_id, sent_at=T0 - timedelta(days=3))

    assert db.register_known_chats(conn) == 0

    user = db.get_user(conn, 1)
    assert (user.created_at, user.topics) == (T0, ("ai",))


def test_register_known_chats_empty_history(conn):
    assert db.register_known_chats(conn) == 0


# --- M6 step 2: migrations, delivery settings, privacy ------------------------------------

OLD_USERS_SCHEMA = """
CREATE TABLE users (
    chat_id       INTEGER PRIMARY KEY,
    created_at    TEXT    NOT NULL,
    last_seen_at  TEXT    NOT NULL,
    topics        TEXT,
    active        INTEGER NOT NULL DEFAULT 1,
    is_admin      INTEGER NOT NULL DEFAULT 0,
    digest_time   TEXT,
    timezone      TEXT
);
"""


def columns(conn, table="users"):
    return [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]


@pytest.fixture
def old_conn(tmp_path):
    """A database whose users table predates ``paused`` / ``last_digest_on``, with one user in it."""
    connection = db.connect(tmp_path / "old.sqlite")
    connection.executescript(OLD_USERS_SCHEMA)
    connection.execute(
        "INSERT INTO users (chat_id, created_at, last_seen_at, topics) VALUES (1, ?, ?, '[\"ai\"]')",
        (db.to_utc_iso(T0), db.to_utc_iso(T0)),
    )
    connection.commit()
    yield connection
    connection.close()


def test_migrations_list_the_new_users_columns():
    assert set(db.MIGRATIONS["users"]) == {"paused", "last_digest_on", "stories"}


def test_init_db_migrates_an_old_users_table_and_returns_the_added_columns(old_conn):
    added = db.init_db(old_conn)

    assert added == {"users": ["paused", "last_digest_on", "stories"]}
    assert {"paused", "last_digest_on", "stories"} <= set(columns(old_conn))


def test_init_db_migration_keeps_existing_rows_with_defaults(old_conn):
    db.init_db(old_conn)

    user = db.get_user(old_conn, 1)
    assert user.topics == ("ai",)
    assert (user.paused, user.last_digest_on) == (False, None)


def test_init_db_migration_is_idempotent(old_conn):
    db.init_db(old_conn)

    assert db.init_db(old_conn) == {}
    assert columns(old_conn).count("paused") == 1


def test_init_db_on_a_fresh_database_adds_nothing(tmp_path):
    connection = db.connect(tmp_path / "fresh.sqlite")
    try:
        assert db.init_db(connection) == {}
        assert {"paused", "last_digest_on"} <= set(columns(connection))
    finally:
        connection.close()


def test_add_missing_columns_adds_only_missing_ones_and_commits(old_conn, tmp_path):
    added = db.add_missing_columns(old_conn, "users", {"timezone": "TEXT", "extra": "INTEGER NOT NULL DEFAULT 3"})

    assert added == ["extra"]
    other = db.connect(tmp_path / "old.sqlite")  # a second connection sees the change: committed
    try:
        assert other.execute("SELECT extra FROM users WHERE chat_id = 1").fetchone()["extra"] == 3
    finally:
        other.close()


def test_add_missing_columns_second_run_adds_nothing(old_conn):
    db.add_missing_columns(old_conn, "users", {"extra": "TEXT"})

    assert db.add_missing_columns(old_conn, "users", {"extra": "TEXT"}) == []


def test_get_user_unreadable_last_digest_on_means_never(conn):
    db.upsert_user_seen(conn, 1, T0)
    conn.execute("UPDATE users SET last_digest_on = 'yesterday' WHERE chat_id = 1")

    assert db.get_user(conn, 1).last_digest_on is None


# setters


def test_set_user_digest_time_round_trip_and_reset(conn):
    db.upsert_user_seen(conn, 1, T0)

    assert db.set_user_digest_time(conn, 1, "07:30") is True
    assert db.get_user(conn, 1).digest_time == "07:30"
    db.set_user_digest_time(conn, 1, None)
    assert db.get_user(conn, 1).digest_time is None


def test_set_user_timezone_round_trip(conn):
    db.upsert_user_seen(conn, 1, T0)

    assert db.set_user_timezone(conn, 1, "Asia/Tokyo") is True
    assert db.get_user(conn, 1).timezone == "Asia/Tokyo"


@pytest.mark.parametrize("paused", [True, False])
def test_set_user_paused_round_trip(conn, paused):
    db.upsert_user_seen(conn, 1, T0)
    db.set_user_paused(conn, 1, not paused)

    assert db.set_user_paused(conn, 1, paused) is True
    assert db.get_user(conn, 1).paused is paused


@pytest.mark.parametrize(
    "setter, value",
    [(db.set_user_digest_time, "07:30"), (db.set_user_timezone, "Asia/Tokyo"), (db.set_user_paused, True)],
)
def test_setters_return_false_for_an_unknown_user(conn, setter, value):
    assert setter(conn, 999, value) is False
    assert db.count_users(conn) == 0


def test_setters_only_touch_their_user(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.upsert_user_seen(conn, 2, T0)

    db.set_user_paused(conn, 1, True)
    db.set_user_digest_time(conn, 1, "07:30")

    other = db.get_user(conn, 2)
    assert (other.paused, other.digest_time) == (False, None)


def test_set_last_digest_on_records_several_users(conn):
    for chat_id in (1, 2):
        db.upsert_user_seen(conn, chat_id, T0)

    db.set_last_digest_on(conn, [(1, date(2026, 12, 15)), (2, date(2026, 12, 14))])

    assert db.get_user(conn, 1).last_digest_on == date(2026, 12, 15)
    assert db.get_user(conn, 2).last_digest_on == date(2026, 12, 14)


def test_set_last_digest_on_never_moves_backwards(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.set_last_digest_on(conn, [(1, date(2026, 12, 16))])

    db.set_last_digest_on(conn, [(1, date(2026, 12, 15))])

    assert db.get_user(conn, 1).last_digest_on == date(2026, 12, 16)


def test_set_last_digest_on_moves_forwards(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.set_last_digest_on(conn, [(1, date(2026, 12, 15))])

    db.set_last_digest_on(conn, [(1, date(2026, 12, 16))])

    assert db.get_user(conn, 1).last_digest_on == date(2026, 12, 16)


def test_set_last_digest_on_unknown_user_creates_nothing(conn):
    db.set_last_digest_on(conn, [(999, date(2026, 12, 15))])

    assert db.count_users(conn) == 0


def test_set_last_digest_on_compares_across_month_and_year_boundaries(conn):
    """ISO strings sort as dates: 2027-01-01 beats 2026-12-31 (and 2026-10-01 beats 2026-09-30)."""
    db.upsert_user_seen(conn, 1, T0)
    db.set_last_digest_on(conn, [(1, date(2027, 1, 1))])
    db.set_last_digest_on(conn, [(1, date(2026, 12, 31))])

    assert db.get_user(conn, 1).last_digest_on == date(2027, 1, 1)


# mark_received_today

DAY = date(2026, 12, 15)
MORNING = datetime(2026, 12, 15, 7, 0, tzinfo=UTC)  # 08:00 in Paris


def digest_story(conn, created_at=MORNING, topic="ai"):
    digest_id = new_digest(conn, topic=topic, created_at=created_at)
    return new_story(conn, digest_id)


def show(conn, chat_id, story_id, sent_at=MORNING, message_id=None):
    message_id = message_id if message_id is not None else 1000 + chat_id
    db.save_story_message(conn, chat_id=chat_id, message_id=message_id, story_id=story_id, sent_at=sent_at)


def test_mark_received_today_marks_users_who_got_todays_digest(conn):
    story = digest_story(conn)
    for chat_id in (1, 2):
        db.upsert_user_seen(conn, chat_id, T0)
    show(conn, 1, story)

    assert db.mark_received_today(conn, DAY, PARIS) == 1

    assert db.get_user(conn, 1).last_digest_on == DAY
    assert db.get_user(conn, 2).last_digest_on is None


def test_mark_received_today_skips_users_with_their_own_timezone(conn):
    story = digest_story(conn)
    db.upsert_user_seen(conn, 1, T0)
    db.set_user_timezone(conn, 1, "Asia/Tokyo")
    show(conn, 1, story)

    assert db.mark_received_today(conn, DAY, PARIS) == 0
    assert db.get_user(conn, 1).last_digest_on is None


def test_mark_received_today_leaves_a_recorded_delivery_alone(conn):
    story = digest_story(conn)
    db.upsert_user_seen(conn, 1, T0)
    db.set_last_digest_on(conn, [(1, date(2026, 12, 20))])
    show(conn, 1, story)

    assert db.mark_received_today(conn, DAY, PARIS) == 0
    assert db.get_user(conn, 1).last_digest_on == date(2026, 12, 20)


def test_mark_received_today_ignores_a_message_sent_yesterday(conn):
    story = digest_story(conn, created_at=MORNING - timedelta(days=1))
    db.upsert_user_seen(conn, 1, T0)
    show(conn, 1, story, sent_at=MORNING - timedelta(days=1))

    assert db.mark_received_today(conn, DAY, PARIS) == 0


def test_mark_received_today_ignores_an_answer_today_about_yesterdays_story(conn):
    """A chat answer recorded today maps to an old digest's story: that's not today's digest."""
    story = digest_story(conn, created_at=MORNING - timedelta(days=1))
    db.upsert_user_seen(conn, 1, T0)
    show(conn, 1, story, sent_at=MORNING)

    assert db.mark_received_today(conn, DAY, PARIS) == 0


def test_mark_received_today_uses_the_local_day_bounds(conn):
    """23:30 UTC on Dec 14 is 00:30 on Dec 15 in Paris: it counts for Dec 15."""
    late = datetime(2026, 12, 14, 23, 30, tzinfo=UTC)
    story = digest_story(conn, created_at=late)
    db.upsert_user_seen(conn, 1, T0)
    show(conn, 1, story, sent_at=late)

    assert db.mark_received_today(conn, DAY, PARIS) == 1


def test_mark_received_today_counts_a_user_once(conn):
    story = digest_story(conn)
    db.upsert_user_seen(conn, 1, T0)
    show(conn, 1, story, message_id=1)
    show(conn, 1, story, message_id=2)

    assert db.mark_received_today(conn, DAY, PARIS) == 1


# chats_with_stories


def test_chats_with_stories_empty_ids_is_an_empty_set(conn):
    assert db.chats_with_stories(conn, []) == set()


def test_chats_with_stories_several_ids_distinct_chats(conn):
    a, b, c = digest_story(conn), digest_story(conn), digest_story(conn)
    show(conn, 1, a, message_id=1)
    show(conn, 1, b, message_id=2)  # chat 1 twice: once in the result
    show(conn, 2, b, message_id=3)
    show(conn, 3, c, message_id=4)  # another story: not asked

    assert db.chats_with_stories(conn, [a, b]) == {1, 2}


def test_chats_with_stories_accepts_a_generator_with_duplicates(conn):
    a = digest_story(conn)
    show(conn, 1, a)

    assert db.chats_with_stories(conn, (x for x in [a, a])) == {1}


def test_chats_with_stories_unknown_ids(conn):
    assert db.chats_with_stories(conn, [12345]) == set()


# delete_user_data


def populate_chat(conn, chat_id, story_id):
    db.upsert_user_seen(conn, chat_id, T0)
    show(conn, chat_id, story_id, message_id=1)
    show(conn, chat_id, story_id, message_id=2)
    turn(conn, story_id, chat_id=chat_id)
    turn(conn, story_id, role="assistant", chat_id=chat_id)
    turn(conn, story_id, chat_id=chat_id)


def test_delete_user_data_removes_every_row_of_the_chat(conn):
    story = digest_story(conn)
    populate_chat(conn, 1, story)

    deleted = db.delete_user_data(conn, 1)

    assert deleted == db.DeletedData(users=1, story_messages=2, chat_turns=3)
    assert db.get_user(conn, 1) is None
    assert conn.execute("SELECT COUNT(*) FROM story_messages WHERE chat_id = 1").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chat_turns WHERE chat_id = 1").fetchone()[0] == 0


def test_delete_user_data_leaves_other_chats_and_digests_alone(conn):
    story = digest_story(conn)
    populate_chat(conn, 1, story)
    populate_chat(conn, 2, story)

    db.delete_user_data(conn, 1)

    assert db.get_user(conn, 2) is not None
    assert conn.execute("SELECT COUNT(*) FROM story_messages WHERE chat_id = 2").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM chat_turns WHERE chat_id = 2").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM digest_stories").fetchone()[0] == 1


def test_delete_user_data_unknown_chat_deletes_nothing(conn):
    assert db.delete_user_data(conn, 999) == db.DeletedData(0, 0, 0)


def test_delete_user_data_with_history_but_no_user_row(conn):
    story = digest_story(conn)
    show(conn, 5, story)

    assert db.delete_user_data(conn, 5) == db.DeletedData(users=0, story_messages=1, chat_turns=0)


# prune_chat_history

CUTOFF = datetime(2026, 11, 15, 8, 0, tzinfo=UTC)


def test_prune_chat_history_deletes_rows_older_than_the_cutoff(conn):
    story = digest_story(conn)
    show(conn, 1, story, sent_at=CUTOFF - timedelta(seconds=1), message_id=1)
    show(conn, 1, story, sent_at=CUTOFF, message_id=2)  # exactly at the cutoff: kept
    show(conn, 1, story, sent_at=CUTOFF + timedelta(days=1), message_id=3)
    turn(conn, story, created_at=CUTOFF - timedelta(days=3))
    turn(conn, story, created_at=CUTOFF)

    assert db.prune_chat_history(conn, CUTOFF) == (1, 1)

    remaining = [r["message_id"] for r in conn.execute("SELECT message_id FROM story_messages ORDER BY message_id")]
    assert remaining == [2, 3]
    assert conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 1


def test_prune_chat_history_compares_in_utc(conn):
    """A cutoff given in Paris time means the same instant: 09:00 Paris = 08:00 UTC."""
    story = digest_story(conn)
    show(conn, 1, story, sent_at=CUTOFF - timedelta(minutes=30))

    assert db.prune_chat_history(conn, CUTOFF.astimezone(PARIS)) == (0, 1)


def test_prune_chat_history_leaves_users_and_digests(conn):
    story = digest_story(conn)
    db.upsert_user_seen(conn, 1, CUTOFF - timedelta(days=90))
    show(conn, 1, story, sent_at=CUTOFF - timedelta(days=60))

    db.prune_chat_history(conn, CUTOFF)

    assert db.get_user(conn, 1) is not None
    assert conn.execute("SELECT COUNT(*) FROM digest_stories").fetchone()[0] == 1


def test_prune_chat_history_pruned_message_is_no_longer_a_story(conn):
    story = digest_story(conn)
    show(conn, 1, story, sent_at=CUTOFF - timedelta(days=1), message_id=7)

    db.prune_chat_history(conn, CUTOFF)

    assert db.get_story_for_message(conn, 1, 7) is None


# --- M6 step 3: fair-use counters (usage) and admin stats ---------------------------------

import threading  # noqa: E402

TODAY = date(2026, 12, 15)
YESTERDAY = date(2026, 12, 14)


def usage_rows(conn, chat_id=None):
    """``{(chat_id, day): (questions, web_searches, llm_calls)}`` straight from the table."""
    query = "SELECT * FROM usage" + ("" if chat_id is None else " WHERE chat_id = ?")
    params = () if chat_id is None else (chat_id,)
    return {
        (r["chat_id"], r["day"]): (r["questions"], r["web_searches"], r["llm_calls"])
        for r in conn.execute(query, params)
    }


def test_init_db_creates_the_usage_table_keyed_by_chat_and_day(conn):
    info = {r["name"]: r["pk"] for r in conn.execute("PRAGMA table_info(usage)")}

    assert set(info) == {"chat_id", "day", "questions", "web_searches", "llm_calls"}
    assert info["chat_id"] == 1 and info["day"] == 2


def test_usage_table_rejects_a_duplicate_chat_and_day(conn):
    conn.execute("INSERT INTO usage (chat_id, day) VALUES (1, '2026-12-15')")

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO usage (chat_id, day) VALUES (1, '2026-12-15')")


def test_usage_counters_default_to_zero(conn):
    conn.execute("INSERT INTO usage (chat_id, day) VALUES (1, '2026-12-15')")

    assert usage_rows(conn) == {(1, "2026-12-15"): (0, 0, 0)}


def test_add_usage_creates_a_row_on_first_use(conn):
    db.add_usage(conn, 1, TODAY, questions=1, llm_calls=1)

    assert usage_rows(conn) == {(1, "2026-12-15"): (1, 0, 1)}


def test_add_usage_increments_an_existing_row(conn):
    db.add_usage(conn, 1, TODAY, questions=1, llm_calls=1)
    db.add_usage(conn, 1, TODAY, questions=2, web_searches=1, llm_calls=3)

    assert usage_rows(conn) == {(1, "2026-12-15"): (3, 1, 4)}


def test_add_usage_with_only_some_fields_leaves_the_others(conn):
    db.add_usage(conn, 1, TODAY, questions=4, web_searches=2, llm_calls=5)
    db.add_usage(conn, 1, TODAY, web_searches=1)

    assert usage_rows(conn) == {(1, "2026-12-15"): (4, 3, 5)}


def test_add_usage_keeps_chats_and_days_apart(conn):
    db.add_usage(conn, 1, TODAY, questions=1)
    db.add_usage(conn, 2, TODAY, questions=2)
    db.add_usage(conn, 1, YESTERDAY, questions=3)

    assert usage_rows(conn) == {
        (1, "2026-12-15"): (1, 0, 0), (2, "2026-12-15"): (2, 0, 0), (1, "2026-12-14"): (3, 0, 0),
    }


def test_add_usage_does_not_commit(conn):
    db.add_usage(conn, 1, TODAY, questions=1)
    conn.rollback()

    assert usage_rows(conn) == {}


def test_get_usage_missing_row_is_zeros(conn):
    assert db.get_usage(conn, 1, TODAY) == db.Usage(0, 0, 0)


def test_get_usage_reads_the_chats_row_for_that_day_only(conn):
    db.add_usage(conn, 1, TODAY, questions=2, web_searches=1, llm_calls=3)
    db.add_usage(conn, 1, YESTERDAY, questions=9)
    db.add_usage(conn, 2, TODAY, questions=7)

    assert db.get_usage(conn, 1, TODAY) == db.Usage(questions=2, web_searches=1, llm_calls=3)


def test_usage_totals_empty_day_is_zeros(conn):
    db.add_usage(conn, 1, YESTERDAY, questions=5)

    assert db.usage_totals(conn, TODAY) == db.UsageTotals(0, 0, 0, 0)


def test_usage_totals_sums_every_chat_of_the_day(conn):
    db.add_usage(conn, 1, TODAY, questions=2, web_searches=1, llm_calls=3)
    db.add_usage(conn, 2, TODAY, questions=5, web_searches=0, llm_calls=5)
    db.add_usage(conn, 3, YESTERDAY, questions=100, web_searches=100, llm_calls=100)

    assert db.usage_totals(conn, TODAY) == db.UsageTotals(users=2, questions=7, web_searches=1, llm_calls=8)


def test_usage_totals_users_counts_only_chats_that_asked(conn):
    db.add_usage(conn, 1, TODAY, questions=1)
    db.add_usage(conn, 2, TODAY, web_searches=1)  # a row without questions

    assert db.usage_totals(conn, TODAY).users == 1


# reserve_question


def test_reserve_question_under_the_caps_counts_a_question_and_a_call(conn):
    status, usage = db.reserve_question(conn, 1, TODAY, per_user=15, total=300)

    assert status == "ok"
    assert usage == db.Usage(questions=1, web_searches=0, llm_calls=1)
    assert usage_rows(conn) == {(1, "2026-12-15"): (1, 0, 1)}


def test_reserve_question_adds_to_the_existing_counters(conn):
    db.add_usage(conn, 1, TODAY, questions=3, web_searches=2, llm_calls=5)
    conn.commit()

    assert db.reserve_question(conn, 1, TODAY, per_user=15, total=300) == ("ok", db.Usage(4, 2, 6))


def test_reserve_question_one_below_the_user_cap_is_ok(conn):
    db.add_usage(conn, 1, TODAY, questions=14, llm_calls=14)
    conn.commit()

    assert db.reserve_question(conn, 1, TODAY, per_user=15, total=300)[0] == "ok"


def test_reserve_question_at_the_user_cap_writes_nothing(conn):
    db.add_usage(conn, 1, TODAY, questions=15, llm_calls=16)
    conn.commit()

    status, usage = db.reserve_question(conn, 1, TODAY, per_user=15, total=300)

    assert status == "user-cap"
    assert usage == db.Usage(15, 0, 16)
    assert usage_rows(conn) == {(1, "2026-12-15"): (15, 0, 16)}


def test_reserve_question_at_the_user_cap_without_a_row_creates_none(conn):
    status, usage = db.reserve_question(conn, 1, TODAY, per_user=0, total=300)

    assert (status, usage) == ("user-cap", db.Usage())
    assert usage_rows(conn) == {}


def test_reserve_question_at_the_global_cap_writes_nothing(conn):
    db.add_usage(conn, 2, TODAY, questions=10, llm_calls=10)
    conn.commit()

    status, usage = db.reserve_question(conn, 1, TODAY, per_user=15, total=10)

    assert (status, usage) == ("global-cap", db.Usage())
    assert usage_rows(conn) == {(2, "2026-12-15"): (10, 0, 10)}


def test_reserve_question_global_cap_counts_only_that_day(conn):
    db.add_usage(conn, 2, YESTERDAY, questions=10)
    conn.commit()

    assert db.reserve_question(conn, 1, TODAY, per_user=15, total=10)[0] == "ok"


def test_reserve_question_user_cap_is_reported_before_the_global_cap(conn):
    db.add_usage(conn, 1, TODAY, questions=5)
    conn.commit()

    assert db.reserve_question(conn, 1, TODAY, per_user=5, total=5)[0] == "user-cap"


def test_reserve_question_without_caps_always_counts(conn):
    db.add_usage(conn, 1, TODAY, questions=1000, llm_calls=1000)
    conn.commit()

    assert db.reserve_question(conn, 1, TODAY, per_user=None, total=None) == ("ok", db.Usage(1001, 0, 1001))


def test_reserve_question_commits(conn, tmp_path):
    db.reserve_question(conn, 1, TODAY, per_user=15, total=300)
    other = db.connect(tmp_path / "test.sqlite")
    try:
        assert db.get_usage(other, 1, TODAY) == db.Usage(1, 0, 1)
    finally:
        other.close()
    assert not conn.in_transaction


def test_reserve_question_refusal_leaves_no_open_transaction(conn):
    db.reserve_question(conn, 1, TODAY, per_user=0, total=None)

    assert not conn.in_transaction


def test_reserve_question_rolls_back_on_error(conn, monkeypatch):
    def half_written(c, chat_id, day, **kwargs):
        c.execute("INSERT INTO usage (chat_id, day, questions) VALUES (?, ?, 1)", (chat_id, day.isoformat()))
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "add_usage", half_written)

    with pytest.raises(sqlite3.OperationalError):
        db.reserve_question(conn, 1, TODAY, per_user=15, total=300)

    assert not conn.in_transaction
    assert usage_rows(conn) == {}


def test_reserve_question_concurrent_threads_never_pass_the_cap(tmp_path):
    """20 threads, one connection each, on a file DB: BEGIN IMMEDIATE serialises check + increment."""
    path = tmp_path / "race.sqlite"
    setup = db.connect(path)
    db.init_db(setup)
    setup.close()
    barrier = threading.Barrier(20)
    statuses = []
    errors = []

    def worker():
        c = db.connect(path)
        try:
            barrier.wait(5)
            statuses.append(db.reserve_question(c, 1, TODAY, per_user=15, total=None)[0])
        except Exception as exc:
            errors.append(exc)
        finally:
            c.close()

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert errors == []
    assert statuses.count("ok") == 15
    assert statuses.count("user-cap") == 5
    check = db.connect(path)
    try:
        assert db.get_usage(check, 1, TODAY) == db.Usage(15, 0, 15)
    finally:
        check.close()


def test_reserve_question_concurrent_chats_never_pass_the_global_cap(tmp_path):
    path = tmp_path / "race.sqlite"
    setup = db.connect(path)
    db.init_db(setup)
    setup.close()
    barrier = threading.Barrier(20)
    statuses = []

    def worker(chat_id):
        c = db.connect(path)
        try:
            barrier.wait(5)
            statuses.append(db.reserve_question(c, chat_id, TODAY, per_user=15, total=12)[0])
        finally:
            c.close()

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert statuses.count("ok") == 12 and statuses.count("global-cap") == 8
    check = db.connect(path)
    try:
        assert db.usage_totals(check, TODAY).questions == 12
    finally:
        check.close()


# delete_user_data and usage


def test_delete_user_data_keep_usage_from_keeps_that_day_and_later(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.add_usage(conn, 1, YESTERDAY, questions=1)
    db.add_usage(conn, 1, TODAY, questions=2)
    db.add_usage(conn, 1, date(2026, 12, 16), questions=3)

    deleted = db.delete_user_data(conn, 1, keep_usage_from=TODAY)

    assert deleted == db.DeletedData(users=1, story_messages=0, chat_turns=0, usage=1)
    assert set(usage_rows(conn)) == {(1, "2026-12-15"), (1, "2026-12-16")}


def test_delete_user_data_without_keep_deletes_every_usage_row(conn):
    db.add_usage(conn, 1, YESTERDAY, questions=1)
    db.add_usage(conn, 1, TODAY, questions=2)

    assert db.delete_user_data(conn, 1).usage == 2
    assert usage_rows(conn) == {}


def test_delete_user_data_leaves_other_chats_usage_alone(conn):
    db.add_usage(conn, 1, YESTERDAY, questions=1)
    db.add_usage(conn, 2, YESTERDAY, questions=2)

    db.delete_user_data(conn, 1, keep_usage_from=TODAY)

    assert usage_rows(conn) == {(2, "2026-12-14"): (2, 0, 0)}


# prune_usage


def test_prune_usage_deletes_rows_before_the_cutoff_only(conn):
    db.upsert_user_seen(conn, 1, T0)
    for day in (date(2026, 11, 14), date(2026, 11, 15), date(2026, 11, 16)):
        db.add_usage(conn, 1, day, questions=1)

    assert db.prune_usage(conn, date(2026, 11, 15)) == 1
    assert set(usage_rows(conn)) == {(1, "2026-11-15"), (1, "2026-11-16")}


def test_prune_usage_without_today_keeps_forgotten_chats_recent_rows(conn):
    db.add_usage(conn, 9, YESTERDAY, questions=1)  # no user row

    assert db.prune_usage(conn, date(2026, 11, 15)) == 0
    assert set(usage_rows(conn)) == {(9, "2026-12-14")}


def test_prune_usage_with_today_deletes_forgotten_chats_past_days(conn):
    db.add_usage(conn, 9, YESTERDAY, questions=1)  # no user row: forgot yesterday
    db.add_usage(conn, 9, TODAY, questions=1)  # forgot today: kept for today's cap

    assert db.prune_usage(conn, date(2026, 11, 15), TODAY) == 1
    assert set(usage_rows(conn)) == {(9, "2026-12-15")}


def test_prune_usage_with_today_leaves_registered_chats_recent_rows(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.add_usage(conn, 1, date(2026, 12, 1), questions=1)
    db.add_usage(conn, 1, YESTERDAY, questions=1)
    db.add_usage(conn, 1, TODAY, questions=1)

    assert db.prune_usage(conn, date(2026, 11, 15), TODAY) == 0
    assert len(usage_rows(conn)) == 3


def test_prune_usage_counts_both_deletes_once_each(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.add_usage(conn, 1, date(2026, 10, 1), questions=1)  # too old
    db.add_usage(conn, 9, date(2026, 10, 1), questions=1)  # too old and forgotten
    db.add_usage(conn, 9, YESTERDAY, questions=1)  # forgotten

    assert db.prune_usage(conn, date(2026, 11, 15), TODAY) == 3
    assert usage_rows(conn) == {}


# user_stats

PARIS_TZ = ZoneInfo("Europe/Paris")


def test_user_stats_empty_table(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)

    assert db.user_stats(conn, start, end) == db.UserStats(0, 0, 0, 0, 0)


def test_user_stats_counts_active_paused_new_and_seen(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)  # 2026-12-14 23:00 UTC .. 2026-12-15 23:00 UTC
    old = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    db.upsert_user_seen(conn, 1, old)  # old, not seen today
    db.upsert_user_seen(conn, 2, old)
    db.upsert_user_seen(conn, 2, T0)  # old, seen today
    db.upsert_user_seen(conn, 3, T0)  # new today
    db.upsert_user_seen(conn, 4, T0)  # new today, then blocked and paused
    db.set_user_active(conn, 4, False)
    db.set_user_paused(conn, 4, True)
    db.set_user_paused(conn, 1, True)

    assert db.user_stats(conn, start, end) == db.UserStats(total=4, active=3, paused=2, new_today=2, seen_today=3)


def test_user_stats_bounds_are_half_open(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)
    db.upsert_user_seen(conn, 1, start)  # first instant of the day: in
    db.upsert_user_seen(conn, 2, end)  # first instant of the next day: out
    db.upsert_user_seen(conn, 3, start - timedelta(seconds=1))  # out

    stats = db.user_stats(conn, start, end)

    assert (stats.new_today, stats.seen_today) == (1, 1)


# digest_deliveries


def test_digest_deliveries_lists_the_days_digests_oldest_first_with_recipients(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)
    late = new_digest(conn, topic="science", created_at=datetime(2026, 12, 15, 9, 0, tzinfo=UTC), model="m2")
    early = new_digest(conn, topic="ai", created_at=MORNING, model="m1")
    new_digest(conn, topic="ai", created_at=datetime(2026, 12, 14, 7, 0, tzinfo=UTC))  # yesterday
    s1 = new_story(conn, early, rank=1)
    s2 = new_story(conn, early, rank=2)
    show(conn, 1, s1, message_id=1)
    show(conn, 1, s2, message_id=2)  # same chat, second story: counted once
    show(conn, 2, s1, message_id=3)

    result = db.digest_deliveries(conn, start, end)

    assert result == [
        db.DigestDelivery(digest_id=early, topic="ai", model="m1", created_at=MORNING, recipients=2),
        db.DigestDelivery(digest_id=late, topic="science", model="m2",
                          created_at=datetime(2026, 12, 15, 9, 0, tzinfo=UTC), recipients=0),
    ]


def test_digest_deliveries_counts_only_its_own_stories(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)
    a = new_digest(conn, topic="ai", created_at=MORNING)
    b = new_digest(conn, topic="science", created_at=MORNING)
    show(conn, 1, new_story(conn, a), message_id=1)
    show(conn, 2, new_story(conn, b), message_id=2)
    show(conn, 3, new_story(conn, b, rank=2), message_id=3)

    assert [d.recipients for d in db.digest_deliveries(conn, start, end)] == [1, 2]


def test_digest_deliveries_created_at_is_aware(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)
    new_digest(conn, created_at=MORNING)

    (delivery,) = db.digest_deliveries(conn, start, end)

    assert delivery.created_at.tzinfo is not None


def test_digest_deliveries_none_in_range(conn):
    start, end = db.local_day_bounds(TODAY, PARIS_TZ)
    new_digest(conn, created_at=end)

    assert db.digest_deliveries(conn, start, end) == []


# article_stats


def test_article_stats_empty(conn):
    assert db.article_stats(conn, MORNING) == db.ArticleStats(total=0, fetched_since=0, per_topic={},
                                                              last_fetched_at=None)


def test_article_stats_counts_topics_recent_and_last_fetch(conn):
    since = datetime(2026, 12, 14, 23, 0, tzinfo=UTC)
    insert(conn, url="https://a/1", content_hash="1", topic="ai", fetched_at=since - timedelta(hours=1))
    insert(conn, url="https://a/2", content_hash="2", topic="ai", fetched_at=since)
    insert(conn, url="https://a/3", content_hash="3", topic="science", fetched_at=MORNING)

    stats = db.article_stats(conn, since)

    assert stats.total == 3
    assert stats.per_topic == {"ai": 2, "science": 1}
    assert stats.fetched_since == 2
    assert stats.last_fetched_at == MORNING


# --- per-user story count (/stories) --------------------------------------------------


def test_init_db_migration_gives_old_users_a_null_stories(old_conn):
    db.init_db(old_conn)

    assert "stories" in columns(old_conn)
    assert db.get_user(old_conn, 1).stories is None


def test_new_user_has_no_stories_choice(conn):
    db.upsert_user_seen(conn, 1, T0)

    assert db.get_user(conn, 1).stories is None


@pytest.mark.parametrize("n", [3, 5, None])
def test_set_user_stories_round_trip(conn, n):
    db.upsert_user_seen(conn, 1, T0)
    db.set_user_stories(conn, 1, 4)

    assert db.set_user_stories(conn, 1, n) is True
    assert db.get_user(conn, 1).stories == n


def test_set_user_stories_unknown_user_returns_false(conn):
    assert db.set_user_stories(conn, 999, 3) is False
    assert db.count_users(conn) == 0


def test_set_user_stories_only_touches_its_user(conn):
    db.upsert_user_seen(conn, 1, T0)
    db.upsert_user_seen(conn, 2, T0)

    db.set_user_stories(conn, 1, 3)

    assert db.get_user(conn, 2).stories is None


def test_stories_choices_empty_table(conn):
    assert db.stories_choices(conn) == {}


def test_stories_choices_counts_null_as_the_default(conn):
    for chat_id in (1, 2, 3, 4):
        db.upsert_user_seen(conn, chat_id, T0)
    db.set_user_stories(conn, 1, 3)
    db.set_user_stories(conn, 2, 3)
    db.set_user_stories(conn, 3, 5)  # explicit 5, merged with the NULL user 4

    assert db.stories_choices(conn, default=5) == {3: 2, 5: 2}


def test_stories_choices_is_ordered_smallest_first(conn):
    for chat_id in (1, 2):
        db.upsert_user_seen(conn, chat_id, T0)
    db.set_user_stories(conn, 2, 3)

    assert list(db.stories_choices(conn, default=5)) == [3, 5]
