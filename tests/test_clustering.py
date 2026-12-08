"""Tests for briefly.cluster.clustering: hand-built vectors, in-memory Qdrant, temp SQLite, fixed now."""
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from qdrant_client import models

from briefly import config, db
from briefly.cluster import clustering
from briefly.cluster.clustering import (
    Cluster,
    build_clusters,
    cluster_labels,
    cluster_topic,
    load_vectors,
    pairwise_distance_summary,
    rank_clusters,
)
from briefly.index import store

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


# --- helpers -----------------------------------------------------------------


def vec(*components, dim=config.DENSE_DIM):
    """A float32 vector of length ``dim`` starting with ``components``, the rest zeros."""
    v = np.zeros(dim, dtype=np.float32)
    v[: len(components)] = components
    return v


def unit(v):
    return v / np.linalg.norm(v)


def angled(cos):
    """A unit vector at cosine similarity ``cos`` to vec(1) (cosine distance 1 - cos)."""
    return vec(cos, np.sqrt(1 - cos**2))


def row(id, published_at, source="Outlet"):
    """A dict standing in for an sqlite3.Row from db.articles_in_window."""
    return {"id": id, "published_at": db.to_utc_iso(published_at), "source": source}


def make_cluster(n_sources=1, size=1, latest=NOW, topic="ai"):
    return Cluster(
        topic=topic,
        article_ids=tuple(range(size)),
        sources=frozenset(f"S{i}" for i in range(n_sources)),
        latest=latest,
    )


def upsert(client, vectors):
    """Upsert {id: dense vector} into the articles collection (created if needed)."""
    store.ensure_collection(client)
    client.upsert(
        collection_name=config.COLLECTION,
        points=[
            models.PointStruct(id=i, vector={store.DENSE_VECTOR: v.tolist()}, payload={})
            for i, v in vectors.items()
        ],
    )


def add_article(conn, n, *, hours_ago, topic="ai", source=None):
    """Insert article ``n`` published ``hours_ago`` before NOW; return its SQLite id."""
    with conn:
        db.insert_article(
            conn, url=f"https://example.com/{n}", content_hash=f"hash-{n}", topic=topic,
            source=source or f"Outlet {n}", title=f"Story {n}",
            published_at=NOW - timedelta(hours=hours_ago),
        )
    return conn.execute("SELECT id FROM articles WHERE url = ?", (f"https://example.com/{n}",)).fetchone()["id"]


@pytest.fixture
def client():
    qdrant = store.get_client(":memory:")
    yield qdrant
    qdrant.close()


# --- config ------------------------------------------------------------------


def test_cluster_distance_threshold_is_a_cosine_distance():
    assert isinstance(config.CLUSTER_DISTANCE_THRESHOLD, float)
    assert 0.0 < config.CLUSTER_DISTANCE_THRESHOLD < 1.0


# --- cluster_labels ----------------------------------------------------------


def test_cluster_labels_empty_input_returns_empty_array():
    labels = cluster_labels(np.empty((0, config.DENSE_DIM), dtype=np.float32), 0.2)

    assert isinstance(labels, np.ndarray)
    assert labels.shape == (0,)


def test_cluster_labels_single_vector_returns_zero_without_sklearn(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("sklearn must not be called for n = 1")

    monkeypatch.setattr(clustering, "AgglomerativeClustering", fail)

    assert cluster_labels(np.stack([vec(1)]), 0.2).tolist() == [0]


def test_cluster_labels_empty_input_does_not_call_sklearn(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("sklearn must not be called for n = 0")

    monkeypatch.setattr(clustering, "AgglomerativeClustering", fail)

    assert cluster_labels(np.empty((0, 4)), 0.2).tolist() == []


def test_cluster_labels_near_identical_vectors_share_a_label():
    labels = cluster_labels(np.stack([vec(1, 0.01), vec(1, 0.02), vec(1, 0)]), 0.2)

    assert len(set(labels.tolist())) == 1


def test_cluster_labels_orthogonal_vectors_get_different_labels():
    labels = cluster_labels(np.stack([vec(1), vec(0, 1), vec(0, 0, 1)]), 0.2)

    assert len(set(labels.tolist())) == 3


def test_cluster_labels_groups_two_stories():
    vectors = np.stack([vec(1, 0.01), vec(0, 1), vec(1, 0.02), vec(0.01, 1)])

    labels = cluster_labels(vectors, 0.2).tolist()

    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1]


def test_cluster_labels_ignores_vector_magnitude():
    """Cosine distance: a scaled copy of a vector is the same story."""
    labels = cluster_labels(np.stack([vec(1, 0.1), vec(10, 1)]), 0.01)

    assert labels[0] == labels[1]


@pytest.mark.parametrize(
    "threshold, merged",
    [(0.5, True), (0.3, True), (0.1, False), (0.05, False)],
)
def test_cluster_labels_threshold_controls_merging(threshold, merged):
    vectors = np.stack([vec(1), angled(0.8)])  # cosine distance 0.2

    labels = cluster_labels(vectors, threshold)

    assert bool(labels[0] == labels[1]) is merged


def test_cluster_labels_uses_average_linkage_not_single():
    """A chain A~B~C where A and C are far apart: single linkage would merge all three."""
    a = vec(1, 0)
    b = unit(vec(1, 1))  # distance to a and to c: 1 - cos(45°) ≈ 0.293
    c = vec(0, 1)  # distance to a: 1.0

    labels = cluster_labels(np.stack([a, b, c]), 0.35).tolist()

    assert len(set(labels)) == 2


# --- build_clusters ----------------------------------------------------------


def test_build_clusters_groups_rows_by_label():
    rows = [row(i, NOW) for i in (1, 2, 3, 4)]

    clusters = build_clusters("ai", rows, [0, 1, 0, 2])

    assert sorted(c.article_ids for c in clusters) == [(1, 3), (2,), (4,)]


def test_build_clusters_sets_topic():
    clusters = build_clusters("science", [row(1, NOW), row(2, NOW)], [0, 1])

    assert {c.topic for c in clusters} == {"science"}


def test_build_clusters_accepts_numpy_labels():
    clusters = build_clusters("ai", [row(1, NOW), row(2, NOW)], np.array([5, 5]))

    assert [c.article_ids for c in clusters] == [(1, 2)]


def test_build_clusters_orders_article_ids_by_published_at():
    rows = [row(1, NOW), row(2, NOW - timedelta(hours=2)), row(3, NOW - timedelta(hours=1))]

    (cluster,) = build_clusters("ai", rows, [0, 0, 0])

    assert cluster.article_ids == (2, 3, 1)


def test_build_clusters_breaks_published_at_ties_by_id():
    rows = [row(9, NOW), row(4, NOW), row(7, NOW)]

    (cluster,) = build_clusters("ai", rows, [0, 0, 0])

    assert cluster.article_ids == (4, 7, 9)


def test_build_clusters_sources_is_frozenset_of_distinct_sources():
    rows = [row(1, NOW, "BBC"), row(2, NOW, "BBC"), row(3, NOW, "Guardian")]

    (cluster,) = build_clusters("ai", rows, [0, 0, 0])

    assert isinstance(cluster.sources, frozenset)
    assert cluster.sources == frozenset({"BBC", "Guardian"})
    assert cluster.n_sources == 2
    assert cluster.size == 3


def test_build_clusters_latest_is_newest_and_aware_utc():
    rows = [row(1, NOW - timedelta(hours=3)), row(2, NOW), row(3, NOW - timedelta(hours=1))]

    (cluster,) = build_clusters("ai", rows, [0, 0, 0])

    assert cluster.latest == NOW
    assert cluster.latest.tzinfo is not None
    assert cluster.latest.utcoffset() == timedelta(0)


def test_build_clusters_works_with_sqlite_rows(conn):
    first = add_article(conn, 1, hours_ago=2, source="BBC")
    second = add_article(conn, 2, hours_ago=1, source="Guardian")
    rows = db.articles_in_window(conn, "ai", NOW - timedelta(hours=5))

    (cluster,) = build_clusters("ai", rows, [0, 0])

    assert cluster.article_ids == (first, second)
    assert cluster.latest == NOW - timedelta(hours=1)


def test_build_clusters_empty_input_gives_no_clusters():
    assert build_clusters("ai", [], []) == []


@pytest.mark.parametrize("labels", [[0], [0, 0, 0]])
def test_build_clusters_mismatched_lengths_raise(labels):
    with pytest.raises(ValueError):
        build_clusters("ai", [row(1, NOW), row(2, NOW)], labels)


# --- rank_clusters -----------------------------------------------------------


def test_rank_clusters_distinct_sources_beat_size():
    big_one_source = make_cluster(n_sources=1, size=5)
    small_two_sources = make_cluster(n_sources=2, size=2)

    assert rank_clusters([big_one_source, small_two_sources]) == [small_two_sources, big_one_source]


def test_rank_clusters_size_breaks_source_ties():
    small = make_cluster(n_sources=2, size=2)
    big = make_cluster(n_sources=2, size=4)

    assert rank_clusters([small, big]) == [big, small]


def test_rank_clusters_size_beats_recency():
    small_fresh = make_cluster(n_sources=1, size=1, latest=NOW)
    big_old = make_cluster(n_sources=1, size=3, latest=NOW - timedelta(days=1))

    assert rank_clusters([small_fresh, big_old]) == [big_old, small_fresh]


def test_rank_clusters_latest_breaks_remaining_ties_newest_first():
    old = make_cluster(latest=NOW - timedelta(hours=5))
    new = make_cluster(latest=NOW)
    mid = make_cluster(latest=NOW - timedelta(hours=1))

    assert rank_clusters([old, new, mid]) == [new, mid, old]


def test_rank_clusters_accepts_iterator_and_returns_list():
    clusters = [make_cluster(), make_cluster(n_sources=2, size=2)]

    ranked = rank_clusters(iter(clusters))

    assert isinstance(ranked, list)
    assert len(ranked) == 2


def test_rank_clusters_empty():
    assert rank_clusters([]) == []


# --- load_vectors ------------------------------------------------------------


def test_load_vectors_empty_ids_returns_empty_dict(client):
    upsert(client, {1: vec(1)})

    assert load_vectors(client, []) == {}


def test_load_vectors_missing_collection_returns_empty_dict(client):
    assert load_vectors(client, [1, 2]) == {}


def test_load_vectors_keyed_by_id_regardless_of_order(client):
    vectors = {1: vec(1), 2: vec(0, 1), 3: vec(0, 0, 1)}
    upsert(client, vectors)

    loaded = load_vectors(client, [3, 1, 2])

    assert set(loaded) == {1, 2, 3}
    for i, expected in vectors.items():
        np.testing.assert_allclose(loaded[i], expected, atol=1e-6)


def test_load_vectors_returns_float32_arrays_with_int_keys(client):
    upsert(client, {5: vec(1)})

    loaded = load_vectors(client, [5])

    (key,) = loaded
    assert type(key) is int
    assert loaded[5].dtype == np.float32
    assert loaded[5].shape == (config.DENSE_DIM,)


def test_load_vectors_missing_ids_are_absent(client):
    upsert(client, {1: vec(1), 2: vec(0, 1)})

    loaded = load_vectors(client, [1, 2, 99])

    assert set(loaded) == {1, 2}


def test_load_vectors_accepts_a_generator(client):
    upsert(client, {1: vec(1), 2: vec(0, 1)})

    loaded = load_vectors(client, (i for i in [1, 2]))

    assert set(loaded) == {1, 2}


# --- cluster_topic -----------------------------------------------------------


def test_cluster_topic_groups_same_story_and_ranks_by_sources(conn, client):
    a = add_article(conn, 1, hours_ago=3, source="BBC")
    b = add_article(conn, 2, hours_ago=2, source="Guardian")
    c = add_article(conn, 3, hours_ago=1, source="Verge")
    upsert(client, {a: vec(1, 0.01), b: vec(1, 0.02), c: vec(0, 1)})

    clusters = cluster_topic(conn, client, "ai", now=NOW, threshold=0.2)

    assert [cl.article_ids for cl in clusters] == [(a, b), (c,)]
    assert clusters[0].sources == frozenset({"BBC", "Guardian"})
    assert all(cl.topic == "ai" for cl in clusters)


def test_cluster_topic_respects_window(conn, client):
    inside = add_article(conn, 1, hours_ago=10)
    outside = add_article(conn, 2, hours_ago=40)
    upsert(client, {inside: vec(1), outside: vec(1)})

    clusters = cluster_topic(conn, client, "ai", now=NOW, window_hours=36)

    assert [cl.article_ids for cl in clusters] == [(inside,)]


def test_cluster_topic_window_hours_is_configurable(conn, client):
    recent = add_article(conn, 1, hours_ago=1)
    older = add_article(conn, 2, hours_ago=5)
    upsert(client, {recent: vec(1), older: vec(0, 1)})

    clusters = cluster_topic(conn, client, "ai", now=NOW, window_hours=2)

    assert [cl.article_ids for cl in clusters] == [(recent,)]


def test_cluster_topic_respects_topic(conn, client):
    ai = add_article(conn, 1, hours_ago=1, topic="ai")
    science = add_article(conn, 2, hours_ago=1, topic="science")
    upsert(client, {ai: vec(1), science: vec(1)})

    clusters = cluster_topic(conn, client, "ai", now=NOW)

    assert [cl.article_ids for cl in clusters] == [(ai,)]


def test_cluster_topic_threshold_is_passed_through(conn, client):
    a = add_article(conn, 1, hours_ago=2)
    b = add_article(conn, 2, hours_ago=1)
    upsert(client, {a: vec(1), b: angled(0.8)})  # cosine distance 0.2

    merged = cluster_topic(conn, client, "ai", now=NOW, threshold=0.5)
    split = cluster_topic(conn, client, "ai", now=NOW, threshold=0.1)

    assert len(merged) == 1
    assert len(split) == 2


def test_cluster_topic_skips_articles_without_vector_with_one_warning(conn, client, caplog):
    a = add_article(conn, 1, hours_ago=3)
    add_article(conn, 2, hours_ago=2)
    add_article(conn, 3, hours_ago=1)
    upsert(client, {a: vec(1)})

    with caplog.at_level(logging.WARNING, logger="briefly.cluster"):
        clusters = cluster_topic(conn, client, "ai", now=NOW)

    assert [cl.article_ids for cl in clusters] == [(a,)]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "2 of 3" in warnings[0].getMessage()


def test_cluster_topic_no_warning_when_all_have_vectors(conn, client, caplog):
    a = add_article(conn, 1, hours_ago=1)
    upsert(client, {a: vec(1)})

    with caplog.at_level(logging.WARNING, logger="briefly.cluster"):
        cluster_topic(conn, client, "ai", now=NOW)

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_cluster_topic_nothing_indexed_returns_empty_with_warning(conn, client, caplog):
    """No collection at all (nothing indexed yet): every article is skipped."""
    add_article(conn, 1, hours_ago=1)

    with caplog.at_level(logging.WARNING, logger="briefly.cluster"):
        clusters = cluster_topic(conn, client, "ai", now=NOW)

    assert clusters == []
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_cluster_topic_naive_now_raises(conn, client):
    with pytest.raises(ValueError, match="timezone-aware"):
        cluster_topic(conn, client, "ai", now=datetime(2026, 12, 8, 12, 0))


def test_cluster_topic_non_utc_aware_now_is_accepted(conn, client):
    a = add_article(conn, 1, hours_ago=1)
    upsert(client, {a: vec(1)})
    paris = timezone(timedelta(hours=1))

    clusters = cluster_topic(conn, client, "ai", now=NOW.astimezone(paris), window_hours=2)

    assert [cl.article_ids for cl in clusters] == [(a,)]


def test_cluster_topic_empty_window_returns_empty_list(conn, client, caplog):
    store.ensure_collection(client)

    with caplog.at_level(logging.WARNING, logger="briefly.cluster"):
        clusters = cluster_topic(conn, client, "ai", now=NOW)

    assert clusters == []
    assert caplog.records == []


def test_cluster_topic_single_article_gives_one_cluster(conn, client):
    a = add_article(conn, 1, hours_ago=1)
    upsert(client, {a: vec(1)})

    (cluster,) = cluster_topic(conn, client, "ai", now=NOW)

    assert cluster.article_ids == (a,)
    assert cluster.latest == NOW - timedelta(hours=1)


# --- pairwise_distance_summary -----------------------------------------------


@pytest.mark.parametrize("n", [0, 1])
def test_pairwise_distance_summary_fewer_than_two_vectors_is_empty(n):
    assert pairwise_distance_summary(np.ones((n, 4), dtype=np.float32)) == {}


def test_pairwise_distance_summary_keys_are_percentiles():
    summary = pairwise_distance_summary(np.stack([vec(1), vec(0, 1)]))

    assert tuple(summary) == clustering.PERCENTILES
    assert all(isinstance(v, float) for v in summary.values())


def test_pairwise_distance_summary_known_vectors():
    """Pairs: (e0, e1) = 1, (e0, 3·e0) = 0, (e1, 3·e0) = 1 → distances [0, 1, 1].

    Linear-interpolation percentiles of [0, 1, 1]: p = 2 * q, capped at 1.
    Scaling e0 by 3 checks that the vectors are normalized first.
    """
    vectors = np.stack([vec(1), vec(0, 1), vec(3)])

    summary = pairwise_distance_summary(vectors)

    assert summary == pytest.approx({1: 0.02, 5: 0.10, 10: 0.20, 25: 0.50, 50: 1.0}, abs=1e-6)


def test_pairwise_distance_summary_ignores_self_distances():
    """Two identical vectors: one pair at distance 0 (the diagonal zeros don't count)."""
    summary = pairwise_distance_summary(np.stack([vec(1, 2), vec(1, 2)]))

    assert all(v == pytest.approx(0.0, abs=1e-6) for v in summary.values())


def test_pairwise_distance_summary_two_orthogonal_vectors_all_one():
    summary = pairwise_distance_summary(np.stack([vec(1), vec(0, 1)]))

    assert all(v == pytest.approx(1.0, abs=1e-6) for v in summary.values())
