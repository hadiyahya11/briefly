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
from datetime import datetime
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from briefly import config
from briefly.db import articles_to_embed, mark_embedded

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "text"


def get_client(path: Path | str = config.QDRANT_PATH) -> QdrantClient:
    """Open the local, embedded Qdrant store at ``path`` (tests use ``":memory:"``).

    In local mode only one client can open a folder at a time (it's locked),
    so a process should create one client and reuse it.
    """
    if str(path) == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(path=str(path))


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
