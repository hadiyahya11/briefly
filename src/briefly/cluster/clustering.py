"""Story clustering: group a topic's recent articles that cover the same story.

Pipeline for one topic (``cluster_topic``):

1. read the articles published in the last ``CLUSTER_WINDOW_HOURS`` from SQLite,
2. fetch their dense ``bge-small`` vectors from Qdrant (already computed by
   the indexer, so nothing is re-embedded here),
3. run agglomerative clustering on cosine distance with a distance threshold,
4. rank the clusters so that stories covered by more distinct outlets come first.

Why agglomerative clustering with a distance threshold, not k-means:

* **The number of stories is unknown.** k-means needs ``k`` up front, and the
  number of stories changes every day. A distance threshold instead says
  "articles closer than this are the same story", which is a property of the
  embedding space, stable from one day to the next.
* **Most articles are singletons.** A news window is mostly one-off pieces,
  with a few stories covered several times. k-means forces every point into one
  of ``k`` centroids, so it would glue unrelated singletons together; with a
  threshold, a lone article simply stays in its own cluster.
* **Cosine distance on unit vectors.** k-means is built on Euclidean means;
  agglomerative clustering works with any pairwise metric.
* **Small n.** A window has at most a few hundred articles, so the O(n²)
  distance matrix is trivial.

Why **average** linkage (the distance between two clusters is the mean of all
pairwise distances between their members):

* *single* linkage merges two clusters if any one pair is close, so it
  "chains": A~B, B~C, C~D can end up in one cluster even when A and D are
  unrelated (e.g. a chain of AI-policy stories);
* *complete* linkage requires every pair to be close, which is too strict for
  news: a short wire item and a long analysis of the same event can sit far
  apart, so it splits real stories;
* *average* is the usual middle ground: robust to one outlier pair, without
  chaining.
"""
import logging
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from qdrant_client import QdrantClient
from sklearn.cluster import AgglomerativeClustering

from briefly import config, db
from briefly.index.store import DENSE_VECTOR

logger = logging.getLogger(__name__)

PERCENTILES = (1, 5, 10, 25, 50)


@dataclass(frozen=True)
class Cluster:
    """One story: the articles of ``topic`` grouped together by clustering.

    ``article_ids`` are ordered by ``published_at`` ascending (the first one
    broke the story); ``latest`` is the newest publication time (aware UTC).
    """

    topic: str
    article_ids: tuple[int, ...]
    sources: frozenset[str]
    latest: datetime

    @property
    def n_sources(self) -> int:
        """Number of distinct outlets covering the story: the main ranking signal."""
        return len(self.sources)

    @property
    def size(self) -> int:
        """Number of articles in the cluster."""
        return len(self.article_ids)


def load_vectors(client: QdrantClient, ids: Iterable[int]) -> dict[int, np.ndarray]:
    """Dense vectors for article ``ids``, keyed by id.

    Qdrant returns the points in any order and silently omits ids it doesn't
    have (articles not indexed yet), so the result is a dict and callers check
    membership. Returns ``{}`` for no ids, or if the collection doesn't exist
    yet (nothing has been indexed).
    """
    ids = list(ids)
    if not ids or not client.collection_exists(config.COLLECTION):
        return {}
    points = client.retrieve(
        collection_name=config.COLLECTION,
        ids=ids,
        with_vectors=[DENSE_VECTOR],
        with_payload=False,
    )
    # named vectors come back as {"dense": [...]}
    return {int(p.id): np.asarray(p.vector[DENSE_VECTOR], dtype=np.float32) for p in points}


def cluster_labels(vectors: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster label per row of ``vectors`` (shape ``(n, dim)``); pure function, no I/O.

    Two groups are merged while their average cosine distance is below
    ``threshold``. sklearn needs at least 2 samples, so n = 0 and n = 1 are
    handled here: no labels, or a single cluster ``[0]``.
    """
    n = len(vectors)
    if n == 0:
        return np.empty(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        metric="cosine",
        linkage="average",
    )
    return model.fit_predict(vectors)


def build_clusters(topic: str, rows: Sequence[sqlite3.Row], labels: Sequence[int]) -> list[Cluster]:
    """Group ``rows`` (from ``db.articles_in_window``) into clusters by ``labels``.

    ``rows[i]`` has label ``labels[i]``. Article ids inside a cluster are sorted
    by ``published_at``; ISO-8601 strings are parsed with ``fromisoformat``,
    which keeps the stored ``+00:00`` offset, so ``latest`` is aware UTC.
    """
    if len(rows) != len(labels):
        raise ValueError(f"{len(rows)} rows but {len(labels)} labels")
    groups: dict[int, list[tuple[datetime, sqlite3.Row]]] = defaultdict(list)
    for row, label in zip(rows, labels):
        groups[int(label)].append((datetime.fromisoformat(row["published_at"]), row))

    clusters = []
    for members in groups.values():
        members.sort(key=lambda m: (m[0], m[1]["id"]))  # id breaks ties deterministically
        clusters.append(
            Cluster(
                topic=topic,
                article_ids=tuple(row["id"] for _, row in members),
                sources=frozenset(row["source"] for _, row in members),
                latest=members[-1][0],
            )
        )
    return clusters


def rank_clusters(clusters: Iterable[Cluster]) -> list[Cluster]:
    """Most important stories first: distinct sources, then size, then recency.

    Distinct sources come first because they measure how widely a story is
    covered: one outlet posting three live updates isn't a bigger story than
    three outlets each covering it once. Size breaks ties (more coverage), and
    recency breaks the rest (fresher news first).
    """
    return sorted(clusters, key=lambda c: (c.n_sources, c.size, c.latest), reverse=True)


def cluster_topic(
    conn: sqlite3.Connection,
    client: QdrantClient,
    topic: str,
    *,
    now: datetime | None = None,
    window_hours: float = config.CLUSTER_WINDOW_HOURS,
    threshold: float = config.CLUSTER_DISTANCE_THRESHOLD,
) -> list[Cluster]:
    """Ranked story clusters for ``topic`` over the ``window_hours`` before ``now``.

    Articles without a vector in Qdrant (not indexed yet) are left out, with
    one warning for the whole batch rather than one per article.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (e.g. datetime.now(timezone.utc))")

    rows = db.articles_in_window(conn, topic, now - timedelta(hours=window_hours))
    vectors = load_vectors(client, (row["id"] for row in rows))

    kept = [row for row in rows if row["id"] in vectors]
    missing = len(rows) - len(kept)
    if missing:
        logger.warning(
            "%s: %d of %d articles in the window have no vector and are skipped; "
            "run `python -m briefly.index`",
            topic, missing, len(rows),
        )
    if not kept:
        return []

    matrix = np.stack([vectors[row["id"]] for row in kept])
    labels = cluster_labels(matrix, threshold)
    clusters = rank_clusters(build_clusters(topic, kept, labels))
    logger.debug("%s: %d articles -> %d clusters", topic, len(kept), len(clusters))
    return clusters


def pairwise_distance_summary(vectors: np.ndarray) -> dict[int, float]:
    """Percentiles (``PERCENTILES``) of the pairwise cosine distances, to pick a threshold.

    Only the upper triangle is used (each pair once, no self-distances). Most
    pairs are unrelated articles, so same-story pairs live in the low
    percentiles: the threshold should sit around there. Empty dict for n < 2.
    """
    if len(vectors) < 2:
        return {}
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    distances = 1.0 - unit @ unit.T
    upper = distances[np.triu_indices(len(vectors), k=1)]
    return {p: float(np.percentile(upper, p)) for p in PERCENTILES}
