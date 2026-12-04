"""Tests for briefly.index.store: in-memory Qdrant and fake embedders (no model downloads)."""
import hashlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from briefly import config, db
from briefly.index import store

BASE_TIME = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)


# --- fakes -------------------------------------------------------------------


class FakeDense:
    """Same interface as fastembed.TextEmbedding: .embed(texts) yields arrays of DENSE_DIM."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
            yield np.random.default_rng(seed).random(config.DENSE_DIM, dtype=np.float32) + 0.01


class FakeSparse:
    """Same interface as fastembed.SparseTextEmbedding: yields objects with .indices/.values."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        for text in texts:
            words = sorted({w.lower() for w in text.split()}) or ["empty"]
            indices = sorted({int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) for w in words})
            yield SimpleNamespace(
                indices=np.array(indices, dtype=np.int64),
                values=np.ones(len(indices), dtype=np.float32),
            )


# --- fixtures and helpers ----------------------------------------------------


@pytest.fixture
def client():
    qdrant = store.get_client(":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def fakes():
    return FakeDense(), FakeSparse()


def insert_many(conn, n, **overrides):
    """Insert n distinct articles; return their SQLite ids in insertion order."""
    with conn:
        for i in range(n):
            fields = dict(
                url=f"https://example.com/story-{i}",
                content_hash=f"hash-{i}",
                topic="ai" if i % 2 == 0 else "science",
                source=f"Outlet {i}",
                title=f"Story number {i}",
                summary=f"Summary {i}",
                text=f"Full text of story {i}. " * 5,
                published_at=BASE_TIME + timedelta(hours=i),
            )
            fields.update(overrides)
            db.insert_article(conn, **fields)
    return [row["id"] for row in conn.execute("SELECT id FROM articles ORDER BY id")]


def embedded_flags(conn):
    return {row["id"]: row["embedded"] for row in conn.execute("SELECT id, embedded FROM articles")}


def qdrant_count(client):
    return client.count(config.COLLECTION, exact=True).count


def run_index(conn, client, fakes, **kwargs):
    dense, sparse = fakes
    return store.index_pending(conn, client, dense=dense, sparse=sparse, **kwargs)


# --- get_client --------------------------------------------------------------


def test_get_client_memory_works(client):
    assert client.get_collections().collections == []


def test_get_client_path_creates_local_store_in_folder(tmp_path):
    path = tmp_path / "q"
    qdrant = store.get_client(path)
    try:
        store.ensure_collection(qdrant)
        assert qdrant.collection_exists(config.COLLECTION)
    finally:
        qdrant.close()
    assert path.is_dir()
    assert any(path.iterdir())


def test_get_client_accepts_str_path(tmp_path):
    qdrant = store.get_client(str(tmp_path / "q"))
    try:
        assert qdrant.get_collections().collections == []
    finally:
        qdrant.close()
    assert (tmp_path / "q").is_dir()


# --- ensure_collection -------------------------------------------------------


def test_ensure_collection_creates_dense_cosine_vector(client):
    store.ensure_collection(client)
    params = client.get_collection(config.COLLECTION).config.params
    dense = params.vectors[store.DENSE_VECTOR]
    assert dense.size == config.DENSE_DIM
    assert dense.distance == models.Distance.COSINE


def test_ensure_collection_creates_sparse_vector_with_idf(client):
    store.ensure_collection(client)
    params = client.get_collection(config.COLLECTION).config.params
    assert params.sparse_vectors[store.SPARSE_VECTOR].modifier == models.Modifier.IDF


def test_ensure_collection_second_call_is_noop(client, monkeypatch):
    store.ensure_collection(client)

    def fail(*args, **kwargs):
        raise AssertionError("create_collection called again")

    monkeypatch.setattr(client, "create_collection", fail)
    store.ensure_collection(client)
    assert client.collection_exists(config.COLLECTION)


def test_ensure_collection_second_call_keeps_points(conn, client, fakes):
    insert_many(conn, 2)
    run_index(conn, client, fakes)
    store.ensure_collection(client)
    assert qdrant_count(client) == 2


# --- embedding_text ----------------------------------------------------------


def row(title="Title", text="", summary=""):
    return {"title": title, "text": text, "summary": summary}


def test_embedding_text_is_title_newline_text():
    assert store.embedding_text(row(text="Body text.", summary="Sum")) == "Title\nBody text."


def test_embedding_text_truncates_text_to_lead_chars():
    text = "a" * (config.EMBED_LEAD_CHARS + 100)
    assert store.embedding_text(row(text=text)) == "Title\n" + "a" * config.EMBED_LEAD_CHARS


def test_embedding_text_falls_back_to_summary_when_text_empty():
    assert store.embedding_text(row(text="", summary="The summary.")) == "Title\nThe summary."


def test_embedding_text_truncates_summary_fallback():
    summary = "s" * (config.EMBED_LEAD_CHARS + 50)
    assert store.embedding_text(row(summary=summary)) == "Title\n" + "s" * config.EMBED_LEAD_CHARS


def test_embedding_text_empty_text_and_summary_gives_title():
    assert store.embedding_text(row(text="", summary="")) == "Title"


def test_embedding_text_handles_none_summary():
    assert store.embedding_text(row(text="", summary=None)) == "Title"


@pytest.mark.parametrize(
    "text, summary",
    [
        ("", ""),
        ("short", ""),
        ("", "x" * 10_000),
        ("y" * 10_000, "x" * 10_000),
        ("z" * config.EMBED_LEAD_CHARS, ""),
    ],
)
def test_embedding_text_never_exceeds_title_plus_lead(text, summary):
    title = "A headline"
    result = store.embedding_text(row(title=title, text=text, summary=summary))
    assert len(result) <= len(title) + 1 + config.EMBED_LEAD_CHARS


def test_embedding_text_works_with_sqlite_row(conn):
    insert_many(conn, 1, title="Headline", text="Lead paragraph.")
    (sqlite_row,) = db.articles_to_embed(conn)
    assert store.embedding_text(sqlite_row) == "Headline\nLead paragraph."


# --- index_pending -----------------------------------------------------------


def test_index_pending_returns_number_indexed(conn, client, fakes):
    insert_many(conn, 3)
    assert run_index(conn, client, fakes) == 3


def test_index_pending_qdrant_count_matches(conn, client, fakes):
    insert_many(conn, 4)
    run_index(conn, client, fakes)
    assert qdrant_count(client) == 4


def test_index_pending_marks_every_row_embedded(conn, client, fakes):
    insert_many(conn, 4)
    run_index(conn, client, fakes)
    assert set(embedded_flags(conn).values()) == {1}


def test_index_pending_point_ids_equal_sqlite_ids(conn, client, fakes):
    ids = insert_many(conn, 3)
    run_index(conn, client, fakes)
    points, _ = client.scroll(config.COLLECTION, limit=100)
    assert sorted(p.id for p in points) == sorted(ids)


def test_index_pending_payload_has_topic_source_and_timestamp(conn, client, fakes):
    ids = insert_many(conn, 2)
    run_index(conn, client, fakes)
    stored = {
        r["id"]: r for r in conn.execute("SELECT id, topic, source, published_at FROM articles")
    }
    points = client.retrieve(config.COLLECTION, ids=ids, with_payload=True)
    assert len(points) == 2
    for point in points:
        expected = stored[point.id]
        assert point.payload["topic"] == expected["topic"]
        assert point.payload["source"] == expected["source"]
        assert isinstance(point.payload["published_at"], float)
        assert point.payload["published_at"] == datetime.fromisoformat(
            expected["published_at"]
        ).timestamp()


def test_index_pending_timestamp_matches_known_utc_time(conn, client, fakes):
    (article_id,) = insert_many(conn, 1)
    run_index(conn, client, fakes)
    (point,) = client.retrieve(config.COLLECTION, ids=[article_id], with_payload=True)
    assert point.payload["published_at"] == BASE_TIME.timestamp()


def test_index_pending_stores_dense_and_sparse_vectors(conn, client, fakes):
    (article_id,) = insert_many(conn, 1)
    run_index(conn, client, fakes)
    (point,) = client.retrieve(config.COLLECTION, ids=[article_id], with_vectors=True)
    assert len(point.vector[store.DENSE_VECTOR]) == config.DENSE_DIM
    sparse = point.vector[store.SPARSE_VECTOR]
    assert len(sparse.indices) > 0
    assert len(sparse.indices) == len(sparse.values)


def test_index_pending_identical_texts_get_identical_dense_vectors(conn, client, fakes):
    """Sanity check of the fake: same embedding text -> same vector, so search is meaningful."""
    with conn:
        for i in range(2):
            db.insert_article(
                conn, url=f"https://e.com/{i}", content_hash=f"h{i}", topic="ai",
                source="S", title="Same", text="Same body", published_at=BASE_TIME,
            )
    run_index(conn, client, fakes)
    a, b = client.retrieve(config.COLLECTION, ids=[1, 2], with_vectors=True)
    assert a.vector[store.DENSE_VECTOR] == pytest.approx(b.vector[store.DENSE_VECTOR])


def test_index_pending_batches_embed_calls(conn, client, fakes):
    insert_many(conn, 5)
    dense, sparse = fakes
    assert run_index(conn, client, fakes, batch_size=2) == 5
    assert dense.calls == 3
    assert sparse.calls == 3
    assert qdrant_count(client) == 5
    assert set(embedded_flags(conn).values()) == {1}


def test_index_pending_second_call_returns_zero(conn, client, fakes):
    insert_many(conn, 3)
    run_index(conn, client, fakes)
    assert run_index(conn, client, fakes) == 0
    assert qdrant_count(client) == 3


def test_index_pending_only_indexes_new_articles_on_rerun(conn, client, fakes):
    insert_many(conn, 2)
    run_index(conn, client, fakes)
    with conn:
        db.insert_article(
            conn, url="https://example.com/late", content_hash="late", topic="ai",
            source="S", title="Late story", published_at=BASE_TIME,
        )
    assert run_index(conn, client, fakes) == 1
    assert qdrant_count(client) == 3


def test_index_pending_creates_collection_on_fresh_client(conn, client, fakes):
    insert_many(conn, 1)
    assert not client.collection_exists(config.COLLECTION)
    run_index(conn, client, fakes)
    assert client.collection_exists(config.COLLECTION)


def test_index_pending_empty_db_returns_zero(conn, client, fakes):
    dense, sparse = fakes
    assert run_index(conn, client, fakes) == 0
    assert dense.calls == 0
    assert sparse.calls == 0


def test_index_pending_crash_keeps_earlier_batches_and_rerun_finishes(conn, client, fakes, monkeypatch):
    ids = insert_many(conn, 5)
    real_upsert = client.upsert
    calls = {"n": 0}

    def flaky_upsert(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("qdrant down")
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(client, "upsert", flaky_upsert)
    with pytest.raises(RuntimeError, match="qdrant down"):
        run_index(conn, client, fakes, batch_size=2)

    flags = embedded_flags(conn)
    assert [flags[i] for i in ids] == [1, 1, 0, 0, 0]
    assert qdrant_count(client) == 2

    monkeypatch.setattr(client, "upsert", real_upsert)
    assert run_index(conn, client, fakes, batch_size=2) == 3
    assert set(embedded_flags(conn).values()) == {1}
    assert qdrant_count(client) == 5


def test_index_pending_reindex_after_reset_overwrites_points(conn, client, fakes):
    """Resetting embedded=0 rebuilds the index without duplicating points (upsert by id)."""
    insert_many(conn, 3)
    run_index(conn, client, fakes)
    with conn:
        conn.execute("UPDATE articles SET embedded = 0")
    assert run_index(conn, client, fakes) == 3
    assert qdrant_count(client) == 3


# --- model caching -----------------------------------------------------------


@pytest.fixture
def clear_model_caches():
    store.dense_model.cache_clear()
    store.sparse_model.cache_clear()
    yield
    store.dense_model.cache_clear()
    store.sparse_model.cache_clear()


def make_counting_class():
    class FakeModel:
        constructed = []

        def __init__(self, model_name, cache_dir=None, **kwargs):
            FakeModel.constructed.append((model_name, cache_dir))

    return FakeModel


def test_dense_model_is_constructed_once_with_models_dir(monkeypatch, clear_model_caches):
    fake = make_counting_class()
    monkeypatch.setattr(store, "TextEmbedding", fake)
    first = store.dense_model()
    second = store.dense_model()
    assert first is second
    assert fake.constructed == [(config.DENSE_MODEL, str(config.MODELS_DIR))]


def test_sparse_model_is_constructed_once_with_models_dir(monkeypatch, clear_model_caches):
    fake = make_counting_class()
    monkeypatch.setattr(store, "SparseTextEmbedding", fake)
    first = store.sparse_model()
    second = store.sparse_model()
    assert first is second
    assert fake.constructed == [(config.SPARSE_MODEL, str(config.MODELS_DIR))]


def test_index_pending_defaults_to_cached_models(conn, client, monkeypatch, clear_model_caches):
    """Without dense/sparse arguments it uses dense_model()/sparse_model()."""

    class DenseModel(FakeDense):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class SparseModel(FakeSparse):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(store, "TextEmbedding", DenseModel)
    monkeypatch.setattr(store, "SparseTextEmbedding", SparseModel)
    insert_many(conn, 2)
    assert store.index_pending(conn, client) == 2
    assert store.dense_model().calls == 1
    assert store.sparse_model().calls == 1
