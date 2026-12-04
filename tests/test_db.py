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
