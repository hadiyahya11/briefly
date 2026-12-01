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
