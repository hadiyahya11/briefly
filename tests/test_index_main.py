"""Tests for the ``python -m briefly.index`` CLI: in-memory Qdrant, temp SQLite, fake embedders."""
import hashlib
import logging
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from briefly import config, db
from briefly.index import __main__ as cli
from briefly.index import store
from briefly.index.store import SearchHit

BASE_TIME = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)


# --- fakes -------------------------------------------------------------------


class FakeDense:
    """fastembed.TextEmbedding stand-in: deterministic pseudo-random vectors."""

    def _vector(self, text):
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        return np.random.default_rng(seed).random(config.DENSE_DIM, dtype=np.float32) + 0.01

    def embed(self, texts):
        for text in texts:
            yield self._vector(text)

    def query_embed(self, query):
        yield self._vector(query)


class FakeSparse:
    """fastembed.SparseTextEmbedding stand-in: one index per lowercase word."""

    def _terms(self, text):
        words = set(re.findall(r"\w+", text.lower()))
        indices = sorted({int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) for w in words})
        return SimpleNamespace(
            indices=np.array(indices, dtype=np.int64), values=np.ones(len(indices), dtype=np.float32)
        )

    def embed(self, texts):
        for text in texts:
            yield self._terms(text)

    def query_embed(self, query):
        yield self._terms(query)


def hit(id, score=0.5, source="Outlet", published_at=BASE_TIME, topic="ai"):
    return SearchHit(id=id, score=score, topic=topic, source=source, published_at=published_at)


def article_row(id, title="A title", url=None):
    return {"id": id, "title": title, "url": url or f"https://example.com/{id}"}


# --- format_hits -------------------------------------------------------------


def test_format_hits_no_hits_says_no_results():
    assert cli.format_hits([], []) == "no results"


def test_format_hits_two_lines_per_hit():
    hits = [hit(1), hit(2)]
    rows = [article_row(1), article_row(2)]

    assert len(cli.format_hits(hits, rows).splitlines()) == 4


def test_format_hits_first_line_has_rank_score_source_date_title():
    line = cli.format_hits(
        [hit(7, score=0.12345, source="BBC News", published_at=datetime(2026, 11, 30, 23, 0, tzinfo=timezone.utc))],
        [article_row(7, title="Rocket lands")],
    ).splitlines()[0]

    assert line.lstrip().startswith("1.")
    assert "0.123 " in line
    assert "0.1234" not in line
    assert "BBC News" in line
    assert "2026-11-30" in line
    assert line.endswith("Rocket lands")


def test_format_hits_url_on_indented_next_line():
    lines = cli.format_hits([hit(3)], [article_row(3, url="https://e.com/story")]).splitlines()

    assert lines[1] == "    https://e.com/story"


def test_format_hits_ranks_follow_hit_order_not_row_order():
    hits = [hit(2, source="Second"), hit(1, source="First")]
    rows = [article_row(1), article_row(2)]

    lines = cli.format_hits(hits, rows).splitlines()

    assert lines[0].lstrip().startswith("1.") and "Second" in lines[0]
    assert lines[2].lstrip().startswith("2.") and "First" in lines[2]


def test_format_hits_uses_source_from_hit():
    line = cli.format_hits([hit(1, source="Nature")], [article_row(1)]).splitlines()[0]

    assert "Nature" in line


def test_format_hits_long_title_is_cut_with_ellipsis():
    title = "x" * (cli.TITLE_WIDTH + 30)

    line = cli.format_hits([hit(1)], [article_row(1, title=title)]).splitlines()[0]

    shown = line.split()[-1]
    assert shown.endswith("…")
    assert len(shown) == cli.TITLE_WIDTH
    assert shown[:-1] == "x" * (cli.TITLE_WIDTH - 1)


def test_format_hits_title_exactly_at_width_is_kept():
    title = "y" * cli.TITLE_WIDTH

    line = cli.format_hits([hit(1)], [article_row(1, title=title)]).splitlines()[0]

    assert line.endswith(title)
    assert "…" not in line


def test_format_hits_skips_hit_without_row():
    hits = [hit(1), hit(99), hit(2)]
    rows = [article_row(1), article_row(2)]

    output = cli.format_hits(hits, rows)

    assert len(output.splitlines()) == 4
    assert "https://example.com/1" in output
    assert "https://example.com/2" in output
    assert "/99" not in output


def test_format_hits_skipped_hit_keeps_original_rank_numbers():
    """A gap in the ranks (1, 3) shows that a hit was dropped."""
    hits = [hit(1), hit(99), hit(2)]
    rows = [article_row(1), article_row(2)]

    lines = cli.format_hits(hits, rows).splitlines()

    assert lines[0].startswith(" 1.")
    assert lines[2].startswith(" 3.")


@pytest.mark.parametrize("rows", [[], [article_row(5)]], ids=["no-rows", "unrelated-row"])
def test_format_hits_all_hits_missing_from_sqlite_suggests_rebuild(rows):
    output = cli.format_hits([hit(98), hit(99)], rows)

    assert output == "no results (search hits not found in SQLite; try --rebuild)"


def test_format_hits_works_with_sqlite_rows(conn):
    db.insert_article(conn, url="https://e.com/real", content_hash="h", topic="ai", source="S",
                      title="Real row", published_at=BASE_TIME)

    output = cli.format_hits([hit(1)], db.get_articles(conn, [1]))

    assert "Real row" in output
    assert "https://e.com/real" in output


# --- check_consistency -------------------------------------------------------


def insert_articles(conn, n, embedded=0):
    with conn:
        for i in range(n):
            db.insert_article(
                conn, url=f"https://example.com/story-{i}", content_hash=f"hash-{i}",
                topic="ai" if i % 2 == 0 else "science", source=f"Outlet {i}",
                title=f"Story number {i}", text=f"Full text of story {i}.",
                published_at=BASE_TIME + timedelta(hours=i),
            )
        if embedded:
            conn.execute("UPDATE articles SET embedded = 1")


def test_check_consistency_silent_when_counts_match(conn, caplog):
    insert_articles(conn, 2, embedded=1)

    with caplog.at_level(logging.WARNING, logger="briefly.index"):
        cli.check_consistency(conn, 2)

    assert caplog.records == []


def test_check_consistency_silent_on_empty_db_and_zero_points(conn, caplog):
    with caplog.at_level(logging.WARNING, logger="briefly.index"):
        cli.check_consistency(conn, 0)

    assert caplog.records == []


@pytest.mark.parametrize("points", [0, 1, 5])
def test_check_consistency_warns_when_counts_differ(conn, caplog, points):
    insert_articles(conn, 3, embedded=1)

    with caplog.at_level(logging.WARNING, logger="briefly.index"):
        cli.check_consistency(conn, points)

    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "3" in record.getMessage()
    assert str(points) in record.getMessage()
    assert "--rebuild" in record.getMessage()


# --- main --------------------------------------------------------------------


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Patch main()'s dependencies; record calls and closes in ``env.events``.

    - get_client returns one in-memory Qdrant client whose close() is spied;
    - db.connect opens the tmp DB (3 committed articles) and remembers the connection;
    - the embedding models are fakes; index_pending / reset_* are wrapped spies.
    """
    db_path = tmp_path / "cli.sqlite"
    setup = db.connect(db_path)
    db.init_db(setup)
    insert_articles(setup, 3)
    setup.close()

    events = []
    client = store.get_client(":memory:")
    real_close = client.close

    def spy_close(*args, **kwargs):
        events.append("client.close")
        return real_close(*args, **kwargs)

    monkeypatch.setattr(client, "close", spy_close)
    monkeypatch.setattr(cli, "get_client", lambda: client)

    conns = []
    real_connect = db.connect

    def fake_connect(*args, **kwargs):
        events.append("db.connect")
        connection = real_connect(db_path)
        conns.append(connection)
        return connection

    monkeypatch.setattr(cli.db, "connect", fake_connect)

    dense, sparse = FakeDense(), FakeSparse()
    monkeypatch.setattr(store, "dense_model", lambda: dense)
    monkeypatch.setattr(store, "sparse_model", lambda: sparse)

    def spy(name, real):
        def wrapper(*args, **kwargs):
            events.append(name)
            return real(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(cli, "index_pending", spy("index_pending", store.index_pending))
    monkeypatch.setattr(cli, "reset_collection", spy("reset_collection", store.reset_collection))
    monkeypatch.setattr(cli.db, "reset_embedded", spy("reset_embedded", db.reset_embedded))

    yield SimpleNamespace(client=client, conns=conns, events=events, db_path=db_path, real_close=real_close)
    real_close()


def run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["briefly.index", *args])
    return cli.main()


def assert_conn_closed(env):
    (connection,) = env.conns
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_main_default_indexes_pending_articles(env, monkeypatch, capsys):
    run_main(monkeypatch)

    out = capsys.readouterr().out
    assert re.search(r"^indexed 3 articles in \d+\.\d s$", out, re.MULTILINE)
    assert "Qdrant: 3 points · SQLite: 3 embedded, 0 pending" in out
    assert env.events.count("index_pending") == 1


def test_main_default_second_run_indexes_nothing(env, monkeypatch, capsys):
    with db.connect(env.db_path) as setup:
        setup.execute("UPDATE articles SET embedded = 1")
    setup.close()
    store.ensure_collection(env.client)

    run_main(monkeypatch)

    assert "indexed 0 articles" in capsys.readouterr().out


def test_main_default_closes_conn_and_client(env, monkeypatch):
    run_main(monkeypatch)

    assert_conn_closed(env)
    assert env.events.count("client.close") == 1


def test_main_default_does_not_reset(env, monkeypatch):
    run_main(monkeypatch)

    assert "reset_collection" not in env.events
    assert "reset_embedded" not in env.events


def test_main_warns_when_sqlite_and_qdrant_out_of_sync(env, monkeypatch, capsys, caplog):
    """SQLite says all 3 are embedded, but the Qdrant collection is empty."""
    with db.connect(env.db_path) as setup:
        setup.execute("UPDATE articles SET embedded = 1")
    setup.close()

    with caplog.at_level(logging.WARNING, logger="briefly.index"):
        run_main(monkeypatch)

    assert "Qdrant: 0 points · SQLite: 3 embedded, 0 pending" in capsys.readouterr().out
    assert any("out of sync" in r.getMessage() for r in caplog.records)


def test_main_rebuild_resets_then_reindexes_everything(env, monkeypatch, capsys):
    pre = db.connect(env.db_path)
    store.index_pending(pre, env.client, dense=FakeDense(), sparse=FakeSparse())
    pre.close()
    assert store.count_points(env.client) == 3

    run_main(monkeypatch, "--rebuild")

    out = capsys.readouterr().out
    assert "indexed 3 articles" in out
    assert "Qdrant: 3 points · SQLite: 3 embedded, 0 pending" in out
    calls = [e for e in env.events if e in ("reset_collection", "reset_embedded", "index_pending")]
    assert calls == ["reset_collection", "reset_embedded", "index_pending"]


def test_main_rebuild_commits_reset(env, monkeypatch):
    """If indexing fails after the reset, the embedded=0 reset is already committed."""
    pre = db.connect(env.db_path)
    store.index_pending(pre, env.client, dense=FakeDense(), sparse=FakeSparse())
    pre.close()

    def boom(conn, client):
        raise RuntimeError("embedding crashed")

    monkeypatch.setattr(cli, "index_pending", boom)
    with pytest.raises(RuntimeError, match="embedding crashed"):
        run_main(monkeypatch, "--rebuild")

    check = db.connect(env.db_path)
    try:
        assert db.count_embedded(check) == 0
    finally:
        check.close()


def test_main_rebuild_closes_conn_and_client(env, monkeypatch):
    run_main(monkeypatch, "--rebuild")

    assert_conn_closed(env)
    assert env.events.count("client.close") == 1


@pytest.fixture
def fake_search(monkeypatch):
    calls = []

    def _search(client, query, **kwargs):
        calls.append((query, kwargs))
        return [hit(2, score=0.9, source="Hit Source"), hit(1, score=0.4)]

    monkeypatch.setattr(cli, "hybrid_search", _search)
    return calls


def test_main_search_prints_formatted_hits(env, fake_search, monkeypatch, capsys):
    run_main(monkeypatch, "--search", "story")

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].lstrip().startswith("1.") and "Hit Source" in lines[0] and "Story number 1" in lines[0]
    assert lines[1] == "    https://example.com/story-1"
    assert lines[3] == "    https://example.com/story-0"


def test_main_search_does_not_index(env, fake_search, monkeypatch, capsys):
    run_main(monkeypatch, "--search", "story")

    assert "index_pending" not in env.events
    assert "indexed" not in capsys.readouterr().out


def test_main_search_defaults(env, fake_search, monkeypatch):
    run_main(monkeypatch, "--search", "story")

    assert fake_search == [("story", {"topic": None, "limit": 10, "mode": "hybrid"})]


def test_main_search_passes_mode_topic_limit(env, fake_search, monkeypatch):
    run_main(monkeypatch, "--search", "rocket", "--mode", "sparse", "--topic", "science", "--limit", "3")

    assert fake_search == [("rocket", {"topic": "science", "limit": 3, "mode": "sparse"})]


def test_main_search_closes_conn_and_client(env, fake_search, monkeypatch):
    run_main(monkeypatch, "--search", "story")

    assert_conn_closed(env)
    assert env.events.count("client.close") == 1


def test_main_search_with_no_hits_prints_no_results(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "hybrid_search", lambda client, query, **kwargs: [])

    run_main(monkeypatch, "--search", "nothing")

    assert capsys.readouterr().out.strip() == "no results"


def test_main_search_hits_missing_from_sqlite_prints_rebuild_hint(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "hybrid_search", lambda client, query, **kwargs: [hit(404)])

    run_main(monkeypatch, "--search", "ghost")

    assert "try --rebuild" in capsys.readouterr().out


def test_main_search_real_hybrid_search_with_fake_models(env, monkeypatch, capsys):
    """End to end without patching hybrid_search: index first, then search the same client."""
    pre = db.connect(env.db_path)
    store.index_pending(pre, env.client, dense=FakeDense(), sparse=FakeSparse())
    pre.close()

    run_main(monkeypatch, "--search", "Story number 2", "--mode", "sparse", "--limit", "1")

    out = capsys.readouterr().out
    assert "https://example.com/story-2" in out


def test_main_rebuild_and_search_are_mutually_exclusive(env, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--rebuild", "--search", "x")

    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err
    assert env.events == []


def test_main_invalid_mode_exits(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--search", "x", "--mode", "bm25")

    assert exc.value.code == 2


def test_main_invalid_topic_exits(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--search", "x", "--topic", "cooking")

    assert exc.value.code == 2


def test_main_qdrant_locked_exits_with_friendly_message(env, monkeypatch, capsys):
    def locked():
        raise RuntimeError(
            "Storage folder data/qdrant_storage is already accessed by another instance of Qdrant client."
        )

    monkeypatch.setattr(cli, "get_client", locked)

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch)

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "in use by another process" in err
    assert "Traceback" not in err
    assert "db.connect" not in env.events  # nothing opened, so nothing to close


def test_main_other_runtime_error_from_get_client_propagates(env, monkeypatch):
    def broken():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli, "get_client", broken)

    with pytest.raises(RuntimeError, match="disk on fire"):
        run_main(monkeypatch)
    assert "db.connect" not in env.events


def test_main_closes_conn_and_client_when_indexing_raises(env, monkeypatch):
    def boom(conn, client):
        raise ValueError("bad batch")

    monkeypatch.setattr(cli, "index_pending", boom)

    with pytest.raises(ValueError, match="bad batch"):
        run_main(monkeypatch)

    assert_conn_closed(env)
    assert env.events.count("client.close") == 1
