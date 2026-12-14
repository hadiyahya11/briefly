"""Vector index: embed articles and store them in local Qdrant.

Every article gets two vectors in one Qdrant point:

* ``"dense"``: a 384-d ``bge-small`` embedding of the title + lead (meaning),
* ``"text"``: a BM25 sparse vector of the same text (exact keywords); Qdrant
  applies the IDF part itself (``Modifier.IDF``).

The point id is the article's SQLite ``id``, so a search hit maps straight back
to the row. SQLite stays the source of truth: the index can always be rebuilt
by resetting ``articles.embedded`` to 0 and running ``index_pending`` again.
"""
import functools
import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from briefly import config
from briefly.db import articles_to_embed, mark_embedded

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "text"
PREFETCH_LIMIT = 50  # candidates per vector before fusion; must be well above the final limit


def get_client(path: Path | str = config.QDRANT_PATH, *, any_thread: bool = False) -> QdrantClient:
    """Open the local, embedded Qdrant store at ``path`` (tests use ``":memory:"``).

    In local mode only one client can open a folder at a time (it's locked),
    so a process should create one client and reuse it.

    ``any_thread=True`` lets threads other than the creating one use the
    client. Local mode persists each collection through a sqlite3 connection
    whose ``check_same_thread`` depends on how SQLite was compiled
    (``THREADSAFE=1`` on conda and Debian, ``2`` on the macOS system build,
    which would make a worker thread fail). The bot needs it (it creates the
    client on the event loop and uses it from ``asyncio.to_thread`` workers);
    it's only safe because the bot serializes every call with a lock.
    """
    if str(path) == ":memory:":
        return QdrantClient(location=":memory:", force_disable_check_same_thread=any_thread)
    return QdrantClient(path=str(path), force_disable_check_same_thread=any_thread)


def ensure_collection(client: QdrantClient) -> None:
    """Create the articles collection if it doesn't exist. Safe to call on every start."""
    if client.collection_exists(config.COLLECTION):
        return
    client.create_collection(
        collection_name=config.COLLECTION,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=config.DENSE_DIM, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    logger.info("created Qdrant collection %r", config.COLLECTION)


# Loading a model takes a few seconds, so each one is created once per process.
# cache_dir: FastEmbed's default cache is in the system temp folder, which macOS
# clears, and then the models would be downloaded again.
@functools.lru_cache(maxsize=1)
def dense_model() -> TextEmbedding:
    return TextEmbedding(config.DENSE_MODEL, cache_dir=str(config.MODELS_DIR))


@functools.lru_cache(maxsize=1)
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=str(config.MODELS_DIR))


def embedding_text(row) -> str:
    """Title + the first ``EMBED_LEAD_CHARS`` of the text (or the summary if there's no text).

    A news story's opening says what it's about; the rest adds detail and
    noise (footers, related links), so embedding only the lead clusters better.
    """
    body = row["text"] or row["summary"] or ""
    return f"{row['title']}\n{body[: config.EMBED_LEAD_CHARS]}".strip()


def _timestamp(iso: str) -> float:
    """ISO-8601 string from SQLite -> Unix timestamp (Qdrant range filters need numbers)."""
    return datetime.fromisoformat(iso).timestamp()


def index_pending(
    conn: sqlite3.Connection,
    client: QdrantClient,
    batch_size: int = 64,
    dense: TextEmbedding | None = None,
    sparse: SparseTextEmbedding | None = None,
) -> int:
    """Embed every article not yet indexed and upsert it into Qdrant; return how many.

    Works in batches: one embedding call per model and one upsert per batch.
    Each batch is upserted **before** its rows are marked ``embedded`` in
    SQLite, so a crash in between only means the batch is redone next time
    (upserting the same id overwrites the point); nothing is lost or duplicated.

    ``dense`` and ``sparse`` default to the cached FastEmbed models; tests pass
    fakes with the same ``.embed()`` interface so no model is downloaded.
    """
    dense = dense or dense_model()
    sparse = sparse or sparse_model()
    ensure_collection(client)

    total = 0
    while rows := articles_to_embed(conn, limit=batch_size):
        texts = [embedding_text(row) for row in rows]
        # .embed() returns generators; list() runs the whole batch at once
        dense_vectors = list(dense.embed(texts))
        sparse_vectors = list(sparse.embed(texts))

        points = [
            models.PointStruct(
                id=row["id"],
                vector={
                    DENSE_VECTOR: dense_vec.tolist(),
                    SPARSE_VECTOR: models.SparseVector(
                        indices=sparse_vec.indices.tolist(), values=sparse_vec.values.tolist()
                    ),
                },
                payload={
                    "topic": row["topic"],
                    "source": row["source"],
                    "published_at": _timestamp(row["published_at"]),
                },
            )
            for row, dense_vec, sparse_vec in zip(rows, dense_vectors, sparse_vectors, strict=True)
        ]
        client.upsert(collection_name=config.COLLECTION, points=points)
        with conn:
            mark_embedded(conn, (row["id"] for row in rows))

        total += len(rows)
        logger.info("indexed %d articles", total)
    return total

SearchMode = Literal["hybrid", "dense", "sparse"]


@dataclass(frozen=True)
class SearchHit:
    """One search result. Load the full article from SQLite by ``id``."""

    id: int
    score: float  # for hybrid: an RRF score, only comparable within one query's results
    topic: str
    source: str
    published_at: datetime  # timezone-aware UTC


def _build_filter(
    topic: str | None, since: datetime | None, exclude_ids: Iterable[int]
) -> models.Filter | None:
    """Qdrant filter for an optional topic, minimum publication time and excluded ids.

    Returns None when there's nothing to filter on.
    """
    must = []
    if topic is not None:
        must.append(models.FieldCondition(key="topic", match=models.MatchValue(value=topic)))
    if since is not None:
        if since.tzinfo is None:  # .timestamp() would silently read it as local time
            raise ValueError(f"naive datetime {since!r}: attach a timezone (e.g. timezone.utc)")
        # payload published_at is a Unix timestamp, so the range compares numbers
        must.append(models.FieldCondition(key="published_at", range=models.Range(gte=since.timestamp())))

    exclude = list(exclude_ids)  # materialize: a generator would always look truthy
    must_not = [models.HasIdCondition(has_id=exclude)] if exclude else []

    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def hybrid_search(
    client: QdrantClient,
    query: str,
    *,
    topic: str | None = None,
    since: datetime | None = None,
    exclude_ids: Iterable[int] = (),
    limit: int = 10,
    mode: SearchMode = "hybrid",
    dense: TextEmbedding | None = None,
    sparse: SparseTextEmbedding | None = None,
    dense_score_threshold: float | None = None,
) -> list[SearchHit]:
    """Return the articles most relevant to ``query``, best first.

    ``mode="hybrid"`` (default) runs a dense search (meaning) and a BM25 sparse
    search (exact words), each over ``PREFETCH_LIMIT`` candidates, and fuses
    the two rankings with Reciprocal Rank Fusion: each article scores
    ``sum(1 / (k + rank))`` over the lists it appears in. Fusing *ranks*
    avoids mixing cosine and BM25 scores, which are on different scales.
    ``"dense"`` and ``"sparse"`` query a single vector, to compare the modes.

    Filters apply to every candidate list: ``topic``, ``since`` (aware
    datetime) and ``exclude_ids`` (e.g. the story's own articles).

    ``dense_score_threshold`` is a relevance floor (minimum cosine similarity
    of the dense vector). RRF fuses ranks, not scores, so on its own it
    always returns ``limit`` hits, however unrelated. With a floor, in hybrid
    mode the BM25 prefetch runs *over the dense candidates that passed it*
    (a nested prefetch), so BM25 only re-ranks articles that are on topic
    and can't bring back an unrelated one through a shared common word. In
    dense mode it's passed straight to Qdrant; sparse mode ignores it (BM25
    scores have no fixed scale). None (default) keeps the plain behaviour.
    """
    if mode not in ("hybrid", "dense", "sparse"):
        raise ValueError(f"unknown search mode {mode!r}: use 'hybrid', 'dense' or 'sparse'")
    if not query.strip():
        return []
    ensure_collection(client)
    query_filter = _build_filter(topic, since, exclude_ids)

    # query_embed, not embed: bge adds its search-query prefix, and BM25 marks
    # which terms are present (Qdrant applies the IDF weighting)
    dense_query = sparse_query = None
    if mode in ("hybrid", "dense"):
        dense_query = next((dense or dense_model()).query_embed(query)).tolist()
    if mode in ("hybrid", "sparse"):
        sparse_emb = next((sparse or sparse_model()).query_embed(query))
        sparse_query = models.SparseVector(
            indices=sparse_emb.indices.tolist(), values=sparse_emb.values.tolist()
        )

    if mode == "hybrid":
        dense_prefetch = models.Prefetch(
            query=dense_query, using=DENSE_VECTOR, limit=PREFETCH_LIMIT, filter=query_filter,
            score_threshold=dense_score_threshold,
        )
        if dense_score_threshold is None:
            sparse_prefetch = models.Prefetch(
                query=sparse_query, using=SPARSE_VECTOR, limit=PREFETCH_LIMIT, filter=query_filter
            )
        else:  # BM25 re-ranks only the dense candidates above the floor
            sparse_prefetch = models.Prefetch(
                prefetch=[dense_prefetch], query=sparse_query, using=SPARSE_VECTOR, limit=PREFETCH_LIMIT
            )
        response = client.query_points(
            collection_name=config.COLLECTION,
            prefetch=[dense_prefetch, sparse_prefetch],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    else:
        response = client.query_points(
            collection_name=config.COLLECTION,
            query=dense_query if mode == "dense" else sparse_query,
            using=DENSE_VECTOR if mode == "dense" else SPARSE_VECTOR,
            query_filter=query_filter,
            score_threshold=dense_score_threshold if mode == "dense" else None,
            limit=limit,
            with_payload=True,
        )

    return [
        SearchHit(
            id=point.id,
            score=point.score,
            topic=point.payload["topic"],
            source=point.payload["source"],
            published_at=datetime.fromtimestamp(point.payload["published_at"], tz=timezone.utc),
        )
        for point in response.points
    ]


def reset_collection(client: QdrantClient) -> None:
    """Delete the collection and recreate it empty (settings come from ``ensure_collection``).

    Destructive, but safe: Qdrant only holds derived data. The caller must also
    reset ``articles.embedded`` (``db.reset_embedded``) so everything is re-indexed.
    """
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    ensure_collection(client)


def count_points(client: QdrantClient) -> int:
    """Number of points in the collection (0 if it doesn't exist yet)."""
    if not client.collection_exists(config.COLLECTION):
        return 0
    return client.count(collection_name=config.COLLECTION).count
