"""Tests for briefly.index.store: in-memory Qdrant and fake embedders (no model downloads)."""
import hashlib
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from briefly import config, db
from briefly.index import store

BASE_TIME = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)


# --- fakes -------------------------------------------------------------------


def dense_vec(**weights):
    """A DENSE_DIM vector with the given components set, e.g. dense_vec(d0=1.0, d1=0.5)."""
    vec = np.zeros(config.DENSE_DIM, dtype=np.float32)
    for key, value in weights.items():
        vec[int(key[1:])] = value
    return vec


class FakeDense:
    """Same interface as fastembed.TextEmbedding: .embed(texts) / .query_embed(text).

    Texts in ``overrides`` get that exact vector; any other text gets a
    deterministic pseudo-random one. ``methods`` records which method was called.
    """

    def __init__(self, overrides=None):
        self.calls = 0  # number of .embed() calls
        self.methods = []
        self.overrides = overrides or {}

    def _vector(self, text):
        if text in self.overrides:
            return np.asarray(self.overrides[text], dtype=np.float32)
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        return np.random.default_rng(seed).random(config.DENSE_DIM, dtype=np.float32) + 0.01

    def embed(self, texts):
        self.calls += 1
        self.methods.append("embed")
        for text in texts:
            yield self._vector(text)

    def query_embed(self, query):
        self.methods.append("query_embed")
        yield self._vector(query)


def sparse_terms(text):
    """Token-based fake BM25: each lowercase word hashes to an index with value 1.0."""
    words = sorted(set(re.findall(r"\w+", text.lower())))
    indices = sorted({int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) for w in words})
    return SimpleNamespace(
        indices=np.array(indices, dtype=np.int64),
        values=np.ones(len(indices), dtype=np.float32),
    )


class FakeSparse:
    """Same interface as fastembed.SparseTextEmbedding: yields objects with .indices/.values."""

    def __init__(self):
        self.calls = 0  # number of .embed() calls
        self.methods = []

    def embed(self, texts):
        self.calls += 1
        self.methods.append("embed")
        for text in texts:
            yield sparse_terms(text)

    def query_embed(self, query):
        self.methods.append("query_embed")
        yield sparse_terms(query)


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



@pytest.mark.parametrize("path", [":memory:", "folder"])
@pytest.mark.parametrize("any_thread", [False, True])
def test_get_client_passes_any_thread_as_check_same_thread_switch(monkeypatch, tmp_path, path, any_thread):
    seen = {}

    class SpyClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(store, "QdrantClient", SpyClient)

    store.get_client(path if path == ":memory:" else tmp_path / path, any_thread=any_thread)

    assert seen["force_disable_check_same_thread"] is any_thread


def test_get_client_defaults_to_same_thread_only(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(store, "QdrantClient", lambda **kwargs: seen.update(kwargs))

    store.get_client(tmp_path / "q")

    assert seen["force_disable_check_same_thread"] is False


def test_get_client_any_thread_folder_client_usable_from_another_thread(tmp_path):
    """The bot creates the client on the event loop and uses it from worker threads."""
    import threading

    qdrant = store.get_client(tmp_path / "q", any_thread=True)
    errors, results = [], []

    def worker():
        try:
            store.ensure_collection(qdrant)
            results.append(qdrant.count(config.COLLECTION, exact=True).count)
        except Exception as exc:  # surfaced by the asserts below
            errors.append(exc)

    try:
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=30)
    finally:
        qdrant.close()
    assert errors == []
    assert results == [0]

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


# --- _build_filter -----------------------------------------------------------


def test_build_filter_none_when_nothing_to_filter():
    assert store._build_filter(None, None, ()) is None


def test_build_filter_topic_condition():
    flt = store._build_filter("ai", None, ())
    assert flt.must_not is None
    (cond,) = flt.must
    assert cond.key == "topic"
    assert cond.match == models.MatchValue(value="ai")


def test_build_filter_since_uses_float_timestamp():
    flt = store._build_filter(None, BASE_TIME, ())
    (cond,) = flt.must
    assert cond.key == "published_at"
    assert isinstance(cond.range.gte, float)
    assert cond.range.gte == BASE_TIME.timestamp()
    assert cond.range.lt is None and cond.range.lte is None and cond.range.gt is None


def test_build_filter_since_in_other_timezone_gives_same_timestamp():
    paris = BASE_TIME.astimezone(timezone(timedelta(hours=1)))
    (cond,) = store._build_filter(None, paris, ()).must
    assert cond.range.gte == BASE_TIME.timestamp()


def test_build_filter_naive_since_raises():
    with pytest.raises(ValueError, match="naive"):
        store._build_filter(None, BASE_TIME.replace(tzinfo=None), ())


@pytest.mark.parametrize(
    "exclude",
    [[3, 5], (3, 5), (i for i in (3, 5))],
    ids=["list", "tuple", "generator"],
)
def test_build_filter_exclude_ids_iterables(exclude):
    flt = store._build_filter(None, None, exclude)
    assert flt.must is None
    (cond,) = flt.must_not
    assert isinstance(cond, models.HasIdCondition)
    assert list(cond.has_id) == [3, 5]


@pytest.mark.parametrize(
    "exclude", [[], (), (i for i in ())], ids=["list", "tuple", "generator"]
)
def test_build_filter_empty_exclude_gives_none(exclude):
    assert store._build_filter(None, None, exclude) is None


def test_build_filter_empty_generator_with_topic_has_no_must_not():
    flt = store._build_filter("ai", None, (i for i in ()))
    assert flt.must_not is None
    assert len(flt.must) == 1


def test_build_filter_combines_all_conditions():
    flt = store._build_filter("science", BASE_TIME, [7])
    assert [c.key for c in flt.must] == ["topic", "published_at"]
    (cond,) = flt.must_not
    assert list(cond.has_id) == [7]


def test_build_filter_since_and_exclude_without_topic():
    flt = store._build_filter(None, BASE_TIME, (1, 2))
    assert [c.key for c in flt.must] == ["published_at"]
    assert list(flt.must_not[0].has_id) == [1, 2]


# --- hybrid_search -----------------------------------------------------------

MODES = ["hybrid", "dense", "sparse"]
QUERY = "election vote"


def add_point(client, point_id, text, vector, topic="ai", source="Src", published_at=BASE_TIME):
    """Upsert one point directly, with a chosen dense vector and the fake sparse terms of text."""
    store.ensure_collection(client)
    terms = sparse_terms(text)
    client.upsert(
        config.COLLECTION,
        points=[
            models.PointStruct(
                id=point_id,
                vector={
                    store.DENSE_VECTOR: np.asarray(vector, dtype=np.float32).tolist(),
                    store.SPARSE_VECTOR: models.SparseVector(
                        indices=terms.indices.tolist(), values=terms.values.tolist()
                    ),
                },
                payload={"topic": topic, "source": source, "published_at": published_at.timestamp()},
            )
        ],
    )


def search(client, query=QUERY, *, dense=None, sparse=None, **kwargs):
    dense = dense or FakeDense({QUERY: dense_vec(d0=1.0)})
    sparse = sparse or FakeSparse()
    return store.hybrid_search(client, query, dense=dense, sparse=sparse, **kwargs)


def ids_of(hits):
    return [hit.id for hit in hits]


@pytest.fixture
def mixed_index(client):
    """Four docs that all mention 'election' (so every mode can return them), varied filters."""
    add_point(client, 1, "election results", dense_vec(d0=1.0), topic="ai",
              published_at=BASE_TIME - timedelta(days=2))
    add_point(client, 2, "election night", dense_vec(d0=1.0, d1=0.3), topic="ai",
              published_at=BASE_TIME)
    add_point(client, 3, "election science", dense_vec(d0=1.0, d1=0.6), topic="science",
              published_at=BASE_TIME + timedelta(hours=1))
    add_point(client, 4, "election polls", dense_vec(d0=1.0, d1=0.9), topic="science",
              published_at=BASE_TIME - timedelta(days=5))
    return client


def test_hybrid_search_returns_search_hits_from_indexed_articles(conn, client):
    ids = insert_many(conn, 3, title="Election vote count")
    store.index_pending(conn, client, dense=FakeDense(), sparse=FakeSparse())
    hits = search(client, limit=10)
    assert sorted(ids_of(hits)) == sorted(ids)
    stored = {
        r["id"]: r for r in conn.execute("SELECT id, topic, source, published_at FROM articles")
    }
    for hit in hits:
        assert isinstance(hit, store.SearchHit)
        assert type(hit.id) is int
        assert isinstance(hit.score, float)
        assert hit.topic == stored[hit.id]["topic"]
        assert hit.source == stored[hit.id]["source"]


def test_hybrid_search_published_at_is_aware_utc_and_equals_stored(conn, client):
    (article_id,) = insert_many(conn, 1, title="Election vote")
    store.index_pending(conn, client, dense=FakeDense(), sparse=FakeSparse())
    (hit,) = search(client)
    assert hit.id == article_id
    assert hit.published_at.tzinfo is not None
    assert hit.published_at.utcoffset() == timedelta(0)
    assert hit.published_at == BASE_TIME


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_respects_limit(mixed_index, mode):
    assert len(search(mixed_index, mode=mode, limit=2)) == 2


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_hybrid_search_blank_query_returns_empty_without_embedding(client, query):
    dense, sparse = FakeDense(), FakeSparse()
    assert store.hybrid_search(client, query, dense=dense, sparse=sparse) == []
    assert dense.methods == []
    assert sparse.methods == []


def test_hybrid_search_invalid_mode_raises_before_embedding(client):
    dense, sparse = FakeDense(), FakeSparse()
    with pytest.raises(ValueError, match="mode"):
        store.hybrid_search(client, QUERY, mode="bm25", dense=dense, sparse=sparse)
    assert dense.methods == []
    assert sparse.methods == []


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_fresh_client_without_collection_returns_empty(client, mode):
    assert not client.collection_exists(config.COLLECTION)
    assert search(client, mode=mode) == []


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_topic_filter(mixed_index, mode):
    hits = search(mixed_index, mode=mode, topic="science")
    assert set(ids_of(hits)) == {3, 4}
    assert {hit.topic for hit in hits} == {"science"}


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_since_filter_is_inclusive(mixed_index, mode):
    """Doc 2 is published exactly at ``since`` (gte), doc 3 after; docs 1 and 4 are older."""
    hits = search(mixed_index, mode=mode, since=BASE_TIME)
    assert set(ids_of(hits)) == {2, 3}


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_exclude_ids(mixed_index, mode):
    hits = search(mixed_index, mode=mode, exclude_ids=(i for i in [1, 3]))
    assert set(ids_of(hits)) == {2, 4}


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_combined_filters(mixed_index, mode):
    hits = search(mixed_index, mode=mode, topic="science", since=BASE_TIME - timedelta(days=10),
                  exclude_ids=[4])
    assert ids_of(hits) == [3]


def test_sparse_mode_only_returns_docs_sharing_a_term(client):
    add_point(client, 1, "election vote tonight", dense_vec(d0=1.0))
    add_point(client, 2, "football match report", dense_vec(d0=1.0))
    add_point(client, 3, "early vote turnout", dense_vec(d1=1.0))
    hits = search(client, mode="sparse")
    assert set(ids_of(hits)) == {1, 3}


def test_sparse_mode_ranks_doc_with_more_matching_terms_first(client):
    add_point(client, 1, "vote counting", dense_vec(d0=1.0))
    add_point(client, 2, "election vote counting", dense_vec(d0=1.0))
    add_point(client, 3, "unrelated", dense_vec(d0=1.0))
    assert ids_of(search(client, mode="sparse"))[0] == 2


def test_dense_mode_ranks_by_vector_similarity(client):
    add_point(client, 1, "x", dense_vec(d1=1.0))
    add_point(client, 2, "y", dense_vec(d0=1.0, d1=0.5))
    add_point(client, 3, "z", dense_vec(d0=1.0))
    add_point(client, 4, "w", dense_vec(d0=1.0, d1=2.0))
    hits = search(client, mode="dense")
    assert ids_of(hits) == [3, 2, 4, 1]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_dense_mode_ignores_keywords(client):
    """A doc with no query terms but the closest vector still comes first in dense mode."""
    add_point(client, 1, "election vote", dense_vec(d1=1.0))
    add_point(client, 2, "football", dense_vec(d0=1.0))
    assert ids_of(search(client, mode="dense"))[0] == 2


def test_hybrid_doc_first_in_both_lists_comes_first(client):
    add_point(client, 1, "election vote", dense_vec(d0=1.0))              # 1st dense, 1st sparse
    add_point(client, 2, "election", dense_vec(d0=1.0, d1=0.5))          # 2nd dense, 2nd sparse
    add_point(client, 3, "football", dense_vec(d0=1.0, d1=1.0))          # 3rd dense, no sparse
    add_point(client, 4, "vote", dense_vec(d0=0.2, d1=1.0))              # 4th dense, 2nd sparse
    hits = search(client, mode="hybrid")
    assert hits[0].id == 1
    assert set(ids_of(hits)) == {1, 2, 3, 4}


def test_hybrid_includes_doc_found_only_by_sparse(client, monkeypatch):
    """With a small prefetch, doc 4 is out of the dense candidates but matches a keyword."""
    monkeypatch.setattr(store, "PREFETCH_LIMIT", 2)
    add_point(client, 1, "alpha", dense_vec(d0=1.0))
    add_point(client, 2, "beta", dense_vec(d0=1.0, d1=0.2))
    add_point(client, 3, "gamma", dense_vec(d0=1.0, d1=0.5))
    add_point(client, 4, "election", dense_vec(d1=1.0))

    dense_only = ids_of(search(client, mode="dense", limit=2))
    assert 4 not in dense_only
    hybrid = ids_of(search(client, mode="hybrid"))
    assert 4 in hybrid
    assert set(hybrid) == {1, 2, 4}


@pytest.mark.parametrize(
    "mode, dense_used, sparse_used",
    [("hybrid", True, True), ("dense", True, False), ("sparse", False, True)],
)
def test_hybrid_search_uses_query_embed_not_embed(client, mode, dense_used, sparse_used):
    add_point(client, 1, "election vote", dense_vec(d0=1.0))
    dense, sparse = FakeDense({QUERY: dense_vec(d0=1.0)}), FakeSparse()
    store.hybrid_search(client, QUERY, mode=mode, dense=dense, sparse=sparse)
    assert dense.methods == (["query_embed"] if dense_used else [])
    assert sparse.methods == (["query_embed"] if sparse_used else [])


def test_hybrid_search_query_with_no_sparse_terms(client):
    """Punctuation-only query: the sparse vector is empty; hybrid still returns dense hits."""
    add_point(client, 1, "election vote", dense_vec(d0=1.0))
    dense = FakeDense({"?!": dense_vec(d0=1.0)})
    assert search(client, "?!", mode="sparse", dense=dense) == []
    assert ids_of(search(client, "?!", mode="hybrid", dense=dense)) == [1]


def test_hybrid_search_defaults_to_cached_models(client, monkeypatch, clear_model_caches):
    class DenseModel(FakeDense):
        def __init__(self, *args, **kwargs):
            super().__init__({QUERY: dense_vec(d0=1.0)})

    class SparseModel(FakeSparse):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(store, "TextEmbedding", DenseModel)
    monkeypatch.setattr(store, "SparseTextEmbedding", SparseModel)
    add_point(client, 1, "election vote", dense_vec(d0=1.0))
    assert ids_of(store.hybrid_search(client, QUERY)) == [1]
    assert store.dense_model().methods == ["query_embed"]
    assert store.sparse_model().methods == ["query_embed"]


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_naive_since_raises_before_embedding(mixed_index, mode):
    dense, sparse = FakeDense({QUERY: dense_vec(d0=1.0)}), FakeSparse()
    with pytest.raises(ValueError, match="naive"):
        store.hybrid_search(mixed_index, QUERY, mode=mode, since=BASE_TIME.replace(tzinfo=None),
                            dense=dense, sparse=sparse)
    assert dense.methods == []
    assert sparse.methods == []


# --- reset_collection --------------------------------------------------------


def test_reset_collection_removes_all_points(conn, client, fakes):
    insert_many(conn, 3)
    run_index(conn, client, fakes)

    store.reset_collection(client)

    assert qdrant_count(client) == 0


def test_reset_collection_creates_collection_when_missing(client):
    assert not client.collection_exists(config.COLLECTION)

    store.reset_collection(client)

    assert client.collection_exists(config.COLLECTION)
    assert qdrant_count(client) == 0


def test_reset_collection_keeps_vector_settings(conn, client, fakes):
    insert_many(conn, 1)
    run_index(conn, client, fakes)

    store.reset_collection(client)

    params = client.get_collection(config.COLLECTION).config.params
    dense = params.vectors[store.DENSE_VECTOR]
    assert (dense.size, dense.distance) == (config.DENSE_DIM, models.Distance.COSINE)
    assert params.sparse_vectors[store.SPARSE_VECTOR].modifier == models.Modifier.IDF


def test_reset_collection_then_reset_embedded_reindexes_everything(conn, client, fakes):
    insert_many(conn, 3)
    run_index(conn, client, fakes)

    store.reset_collection(client)
    with conn:
        db.reset_embedded(conn)

    assert run_index(conn, client, fakes) == 3
    assert qdrant_count(client) == 3


# --- count_points ------------------------------------------------------------


def test_count_points_zero_when_collection_missing(client):
    assert store.count_points(client) == 0
    assert not client.collection_exists(config.COLLECTION)


def test_count_points_zero_for_empty_collection(client):
    store.ensure_collection(client)

    assert store.count_points(client) == 0


def test_count_points_matches_indexed_articles(conn, client, fakes):
    insert_many(conn, 4)
    run_index(conn, client, fakes)

    assert store.count_points(client) == 4


# --- hybrid_search: dense_score_threshold ---------------------------------------


@pytest.fixture
def floor_index(client):
    """Doc 1 is close in meaning (cosine 1.0) but shares no keyword; doc 2 shares the
    keywords but is unrelated in meaning (cosine 0); doc 3 is in between (cosine ~0.71)."""
    add_point(client, 1, "alpha", dense_vec(d0=1.0))
    add_point(client, 2, "election vote", dense_vec(d1=1.0))
    add_point(client, 3, "election", dense_vec(d0=1.0, d1=1.0))
    return client


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_search_threshold_none_keeps_plain_results(floor_index, mode):
    assert ids_of(search(floor_index, mode=mode, dense_score_threshold=None)) == ids_of(search(floor_index, mode=mode))


def test_hybrid_mode_without_threshold_brings_back_keyword_only_match(floor_index):
    assert 2 in ids_of(search(floor_index, mode="hybrid"))


def test_hybrid_mode_threshold_excludes_sparse_only_match_below_dense_floor(floor_index):
    """The BM25 prefetch runs over the dense candidates above the floor, so doc 2 can't sneak in."""
    hits = ids_of(search(floor_index, mode="hybrid", dense_score_threshold=0.5))

    assert set(hits) == {1, 3}


def test_hybrid_mode_threshold_keeps_only_points_above_floor(floor_index):
    assert ids_of(search(floor_index, mode="hybrid", dense_score_threshold=0.9)) == [1]


def test_hybrid_mode_threshold_above_every_point_returns_nothing(floor_index):
    assert search(floor_index, mode="hybrid", dense_score_threshold=1.01) == []


def test_hybrid_mode_threshold_still_applies_filters(floor_index):
    add_point(floor_index, 4, "election", dense_vec(d0=1.0), topic="science")

    hits = ids_of(search(floor_index, mode="hybrid", dense_score_threshold=0.5, topic="ai", exclude_ids=[3]))

    assert hits == [1]


def test_dense_mode_respects_threshold(floor_index):
    hits = search(floor_index, mode="dense", dense_score_threshold=0.5)

    assert ids_of(hits) == [1, 3]
    assert all(hit.score >= 0.5 for hit in hits)


def test_sparse_mode_ignores_threshold(floor_index):
    assert set(ids_of(search(floor_index, mode="sparse", dense_score_threshold=0.99))) == {2, 3}
