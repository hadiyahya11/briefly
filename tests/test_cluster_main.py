"""Tests for the ``python -m briefly.cluster`` CLI: in-memory Qdrant, temp SQLite, fixed now."""
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from briefly import config, db
from briefly.cluster import __main__ as cli
from briefly.cluster.clustering import Cluster
from briefly.index import store
from briefly.sources import load_sources

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


# --- helpers -----------------------------------------------------------------


def vec(*components):
    v = np.zeros(config.DENSE_DIM, dtype=np.float32)
    v[: len(components)] = components
    return v


def cluster(ids, sources=("S",), latest=NOW, topic="ai"):
    return Cluster(topic=topic, article_ids=tuple(ids), sources=frozenset(sources), latest=latest)


def article(id, title="A title", source="Outlet"):
    """A dict standing in for an sqlite3.Row from db.get_articles."""
    return {"id": id, "title": title, "source": source}


# --- format_clusters ---------------------------------------------------------


def test_format_clusters_empty_list_is_header_only():
    output = cli.format_clusters("ai", [], [])

    assert output == "== ai: 0 articles · 0 clusters · 0 with ≥2 sources · 0% singletons"


def test_format_clusters_header_counts():
    clusters = [
        cluster([1, 2, 3], sources=("A", "B")),
        cluster([4, 5], sources=("A",)),
        cluster([6], sources=("C",)),
        cluster([7], sources=("D",)),
    ]

    header = cli.format_clusters("science", clusters, [], top=0).splitlines()[0]

    assert header == "== science: 7 articles · 4 clusters · 1 with ≥2 sources · 50% singletons"


def test_format_clusters_cluster_line_has_rank_sources_size_latest():
    clusters = [cluster([1, 2], sources=("A", "B"), latest=datetime(2026, 12, 7, 9, 5, tzinfo=timezone.utc))]

    line = cli.format_clusters("ai", clusters, []).splitlines()[1]

    assert line.startswith("#1 ")
    assert "2 src · 2 art · latest 2026-12-07 09:05" in line


def test_format_clusters_lists_article_source_and_title_in_cluster_order():
    clusters = [cluster([2, 1], sources=("BBC", "Guardian"))]
    rows = [article(1, "Second title", "Guardian"), article(2, "First title", "BBC")]

    lines = cli.format_clusters("ai", clusters, rows).splitlines()

    assert len(lines) == 4
    assert lines[2].split() == ["BBC", "First", "title"]
    assert lines[3].split() == ["Guardian", "Second", "title"]
    assert lines[2].startswith("      ")


def test_format_clusters_truncates_to_top_n():
    clusters = [cluster([i]) for i in range(1, 6)]
    rows = [article(i, f"Title {i}") for i in range(1, 6)]

    output = cli.format_clusters("ai", clusters, rows, top=2)

    assert "#1 " in output and "#2 " in output
    assert "#3" not in output
    assert "Title 3" not in output
    assert "5 clusters" in output.splitlines()[0]  # header still counts every cluster


def test_format_clusters_top_larger_than_cluster_count_shows_all():
    clusters = [cluster([1]), cluster([2])]

    output = cli.format_clusters("ai", clusters, [], top=10)

    assert "#2 " in output
    assert "#3" not in output


def test_format_clusters_skips_articles_missing_from_rows():
    clusters = [cluster([1, 99, 2])]
    rows = [article(1, "One"), article(2, "Two")]

    lines = cli.format_clusters("ai", clusters, rows).splitlines()

    assert len(lines) == 4  # header, cluster line, two articles
    assert lines[2].endswith("One")
    assert lines[3].endswith("Two")


def test_format_clusters_long_title_is_cut_with_ellipsis():
    title = "x" * (cli.TITLE_WIDTH + 10)

    line = cli.format_clusters("ai", [cluster([1])], [article(1, title)]).splitlines()[-1]

    shown = line.split()[-1]
    assert len(shown) == cli.TITLE_WIDTH
    assert shown == "x" * (cli.TITLE_WIDTH - 1) + "…"


def test_format_clusters_title_at_width_is_kept():
    title = "y" * cli.TITLE_WIDTH

    line = cli.format_clusters("ai", [cluster([1])], [article(1, title)]).splitlines()[-1]

    assert line.endswith(title)


def test_format_clusters_stats_line_after_header():
    stats = {1: 0.1234, 5: 0.2, 50: 0.75}

    lines = cli.format_clusters("ai", [], [], stats=stats).splitlines()

    assert len(lines) == 2
    assert lines[1] == "   cosine distance percentiles: p1=0.123  p5=0.200  p50=0.750"


@pytest.mark.parametrize("stats", [None, {}])
def test_format_clusters_no_stats_line_when_stats_missing_or_empty(stats):
    output = cli.format_clusters("ai", [], [], stats=stats)

    assert "percentiles" not in output


def test_format_clusters_works_with_sqlite_rows(conn):
    with conn:
        db.insert_article(conn, url="https://e.com/1", content_hash="h", topic="ai", source="Nature",
                          title="Real row", published_at=NOW)

    output = cli.format_clusters("ai", [cluster([1])], db.get_articles(conn, [1]))

    assert "Nature" in output
    assert "Real row" in output


# --- main --------------------------------------------------------------------


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is None else NOW.astimezone(tz)


def seed(db_path, client):
    """Two AI articles on one story (two outlets), one other AI story, one science article.

    Returns {name: id}. The story pair has cosine distance 0.2.
    """
    conn = db.connect(db_path)
    db.init_db(conn)
    specs = [
        ("story_a", "ai", "BBC", "Chip export rules tightened", 3, vec(1, 0)),
        ("story_b", "ai", "Guardian", "US tightens chip export rules", 2, vec(0.8, 0.6)),
        ("other", "ai", "Verge", "New phone review", 1, vec(0, 0, 1)),
        ("sci", "science", "Nature", "Comet spotted", 1, vec(0, 0, 0, 1)),
        ("old", "ai", "Wired", "Ancient news", 100, vec(1, 0)),
    ]
    ids = {}
    with conn:
        for name, topic, source, title, hours_ago, _ in specs:
            db.insert_article(conn, url=f"https://e.com/{name}", content_hash=name, topic=topic,
                              source=source, title=title, published_at=NOW - timedelta(hours=hours_ago))
            ids[name] = conn.execute("SELECT id FROM articles WHERE content_hash = ?", (name,)).fetchone()["id"]
    conn.close()

    store.ensure_collection(client)
    client.upsert(
        collection_name=config.COLLECTION,
        points=[
            models.PointStruct(id=ids[name], vector={store.DENSE_VECTOR: v.tolist()}, payload={})
            for name, *_, v in specs
        ],
    )
    return ids


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Patch main()'s dependencies: tmp DB, one in-memory Qdrant client, fixed now; spy closes."""
    db_path = tmp_path / "cli.sqlite"
    client = store.get_client(":memory:")
    ids = seed(db_path, client)

    events = []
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
    monkeypatch.setattr(cli, "datetime", FixedDatetime)

    yield SimpleNamespace(client=client, conns=conns, events=events, ids=ids, db_path=db_path)
    real_close()


def dump(db_path):
    """Every article row, to check that a run changed nothing."""
    check = sqlite3.connect(db_path)  # not db.connect: main()'s fixture patches it
    try:
        return [tuple(row) for row in check.execute("SELECT * FROM articles ORDER BY id")]
    finally:
        check.close()


def run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["briefly.cluster", *args])
    return cli.main()


@pytest.fixture
def spy_cluster_topic(monkeypatch):
    calls = []
    real = cli.cluster_topic

    def wrapper(conn, client, topic, **kwargs):
        calls.append((topic, kwargs))
        return real(conn, client, topic, **kwargs)

    monkeypatch.setattr(cli, "cluster_topic", wrapper)
    return calls


def test_main_topic_run_prints_ranked_clusters(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "ai", "--threshold", "0.3")

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "== ai: 3 articles · 2 clusters · 1 with ≥2 sources · 50% singletons"
    assert lines[1].startswith("#1 ") and "2 src · 2 art" in lines[1]
    assert lines[2].split()[0] == "BBC"  # oldest article of the story first
    assert lines[3].split()[0] == "Guardian"
    assert lines[4].startswith("#2 ") and "1 src · 1 art" in lines[4]
    assert "New phone review" in lines[5]


def test_main_topic_run_only_clusters_that_topic(env, monkeypatch, capsys, spy_cluster_topic):
    run_main(monkeypatch, "--topic", "ai")

    out = capsys.readouterr().out
    assert [topic for topic, _ in spy_cluster_topic] == ["ai"]
    assert "== science" not in out
    assert "Comet spotted" not in out
    assert "Ancient news" not in out  # outside the 36 h window


def test_main_default_runs_every_topic(env, monkeypatch, capsys, spy_cluster_topic):
    run_main(monkeypatch)

    out = capsys.readouterr().out
    topics = [topic for topic, _ in spy_cluster_topic]
    assert set(topics) == {t.key for t in load_sources()}
    assert "== sports: 0 articles · 0 clusters" in out
    assert "Comet spotted" in out
    assert "\n\n== " in out  # reports separated by a blank line


def test_main_default_threshold_and_window_from_config(env, monkeypatch, spy_cluster_topic):
    run_main(monkeypatch, "--topic", "ai")

    ((_, kwargs),) = spy_cluster_topic
    assert kwargs["threshold"] == config.CLUSTER_DISTANCE_THRESHOLD
    assert kwargs["window_hours"] == config.CLUSTER_WINDOW_HOURS
    assert kwargs["now"] == NOW


def test_main_passes_threshold_and_window_through(env, monkeypatch, spy_cluster_topic):
    run_main(monkeypatch, "--topic", "ai", "--threshold", "0.05", "--window-hours", "200")

    ((_, kwargs),) = spy_cluster_topic
    assert kwargs["threshold"] == 0.05
    assert kwargs["window_hours"] == 200.0


@pytest.mark.parametrize("threshold, n_clusters", [("0.3", 2), ("0.1", 3)])
def test_main_threshold_changes_clustering(env, monkeypatch, capsys, threshold, n_clusters):
    """The story pair sits at cosine distance 0.2: merged at 0.3, split at 0.1."""
    run_main(monkeypatch, "--topic", "ai", "--threshold", threshold)

    header = capsys.readouterr().out.splitlines()[0]
    assert f"· {n_clusters} clusters ·" in header


def test_main_window_hours_widens_window(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "ai", "--window-hours", "200")

    out = capsys.readouterr().out
    assert out.startswith("== ai: 4 articles")
    assert "Ancient news" in out


def test_main_top_limits_shown_clusters(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "ai", "--top", "1", "--threshold", "0.3")

    out = capsys.readouterr().out
    assert "#1 " in out
    assert "#2" not in out
    assert "New phone review" not in out


def test_main_stats_prints_percentiles(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "ai", "--stats")

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("   cosine distance percentiles: p1=")


def test_main_without_stats_has_no_percentiles(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "ai")

    assert "percentiles" not in capsys.readouterr().out


def test_main_stats_skipped_for_topic_with_fewer_than_two_vectors(env, monkeypatch, capsys):
    run_main(monkeypatch, "--topic", "science", "--stats")

    assert "percentiles" not in capsys.readouterr().out


def test_main_closes_conn_and_client(env, monkeypatch):
    run_main(monkeypatch, "--topic", "ai")

    (connection,) = env.conns
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    assert env.events.count("client.close") == 1


def test_main_closes_conn_and_client_when_clustering_raises(env, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("bad vectors")

    monkeypatch.setattr(cli, "cluster_topic", boom)

    with pytest.raises(ValueError, match="bad vectors"):
        run_main(monkeypatch, "--topic", "ai")

    (connection,) = env.conns
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    assert env.events.count("client.close") == 1


def test_main_does_not_write_to_sqlite_or_qdrant(env, monkeypatch):
    def no_writes(*args, **kwargs):
        raise AssertionError("the cluster CLI must only read from Qdrant")

    for method in ("upsert", "delete", "delete_collection", "create_collection", "set_payload"):
        monkeypatch.setattr(env.client, method, no_writes)

    before = dump(env.db_path)

    run_main(monkeypatch, "--stats")

    assert dump(env.db_path) == before


def test_main_invalid_topic_exits(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--topic", "cooking")

    assert exc.value.code == 2
    assert env.events == []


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
    assert "db.connect" not in env.events


def test_main_other_runtime_error_from_get_client_propagates(env, monkeypatch):
    def broken():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli, "get_client", broken)

    with pytest.raises(RuntimeError, match="disk on fire"):
        run_main(monkeypatch)
    assert "db.connect" not in env.events
