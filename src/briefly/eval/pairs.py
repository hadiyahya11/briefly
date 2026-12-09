"""Sample article pairs from the clustering windows, stratified by cosine distance.

Why stratify instead of sampling pairs uniformly: a 36 h window of ~100
articles has ~5,000 pairs, and over 95% of them are obviously unrelated
(cosine distance well above 0.30). A uniform sample of 120 pairs would hold
almost no same-story pair and almost none near the threshold, so it couldn't
tell 0.18 from 0.25. The pairs are therefore drawn from three buckets:

* **close** (< 0.18): mostly same-story pairs; measures recall,
* **borderline** (0.18-0.30): where the threshold decision lives, so it
  gets the largest share,
* **far** (> 0.30): a sanity check that the clustering never merges these.

The price: the sample is not representative of all pairs, so the precision
and recall it gives are about the hard cases (pessimistic), not population
rates. That's fine for *choosing* a threshold, which is what this is for.

A window is rebuilt exactly as clustering sees it (``load_window``), and the
window's end and size are written next to each pair, so ``metrics.sweep``
can rebuild the same window later.
"""
import logging
import random
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from qdrant_client import QdrantClient

from briefly import config, db
from briefly.cluster.clustering import load_vectors

logger = logging.getLogger(__name__)

BUCKETS = ("close", "borderline", "far")


@dataclass(frozen=True)
class Pair:
    """Two articles of one topic window and their cosine distance (``a_id < b_id``)."""

    a_id: int
    b_id: int
    topic: str
    distance: float

    @property
    def bucket(self) -> str:
        return bucket_of(self.distance)


@dataclass(frozen=True)
class Window:
    """The articles of one topic window that have a vector, and their vectors.

    ``ids[i]`` is the article of row ``i`` of ``vectors`` (shape ``(n, dim)``);
    the order is ``articles_in_window``'s (oldest first), the same as
    ``cluster_topic`` uses.
    """

    topic: str
    end: datetime
    ids: tuple[int, ...]
    vectors: np.ndarray

    @property
    def size(self) -> int:
        return len(self.ids)


def bucket_of(distance: float, edges: Sequence[float] = config.EVAL_BUCKET_EDGES) -> str:
    """``"close"`` below the first edge, ``"far"`` above the second, else ``"borderline"``."""
    low, high = edges
    if distance < low:
        return "close"
    if distance > high:
        return "far"
    return "borderline"


def _check_aware(now: datetime) -> None:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (e.g. datetime.now(timezone.utc))")


def load_window(
    conn: sqlite3.Connection,
    client: QdrantClient,
    topic: str,
    *,
    end: datetime,
    window_hours: float = config.CLUSTER_WINDOW_HOURS,
) -> Window:
    """The window ``cluster_topic`` would have clustered at time ``end``.

    Same articles as ``cluster_topic`` (``articles_in_window`` minus those
    without a vector), with one addition: articles **fetched after** ``end``
    are left out. ``articles_in_window`` has no upper bound because clustering
    always runs at "now"; but the eval rebuilds a past window, and a later
    ingest can add articles whose ``published_at`` falls inside it. Filtering
    on ``fetched_at`` reproduces the window as it was (as long as the articles
    haven't been pruned since).
    """
    _check_aware(end)
    end_iso = db.to_utc_iso(end)
    rows = [
        row
        for row in db.articles_in_window(conn, topic, end - timedelta(hours=window_hours))
        if row["fetched_at"] <= end_iso  # both ISO-8601 UTC: string order is time order
    ]
    vectors = load_vectors(client, (row["id"] for row in rows))
    ids = tuple(row["id"] for row in rows if row["id"] in vectors)
    if len(ids) < len(rows):
        logger.warning("%s: %d of %d window articles have no vector", topic, len(rows) - len(ids), len(rows))
    matrix = np.stack([vectors[i] for i in ids]) if ids else np.empty((0, config.DENSE_DIM), dtype=np.float32)
    return Window(topic=topic, end=end, ids=ids, vectors=matrix)


def distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine distances (1 - cosine similarity), the metric clustering uses."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return 1.0 - unit @ unit.T


def window_pairs(window: Window) -> list[Pair]:
    """Every pair of the window once (``a_id < b_id``), sorted by ids for determinism."""
    if window.size < 2:
        return []
    dist = distance_matrix(window.vectors)
    pairs = []
    for i, j in zip(*np.triu_indices(window.size, k=1)):
        a, b = window.ids[i], window.ids[j]
        if a > b:
            a, b = b, a
        pairs.append(Pair(a_id=a, b_id=b, topic=window.topic, distance=round(float(dist[i, j]), 4)))
    return sorted(pairs, key=lambda p: (p.a_id, p.b_id))


def allocate(n: int, available: Mapping[str, int]) -> dict[str, int]:
    """Split ``n`` samples between topics as evenly as possible, capped by ``available``.

    "Water filling": each topic gets an equal share; a topic with fewer pairs
    than its share gives all it has, and the rest is shared again among the
    others. So a topic with many borderline pairs (sports) can't crowd out
    the others, yet no quota is wasted on a topic that has few. Leftover
    units from uneven division go to topics in sorted key order.
    """
    quota = {key: 0 for key in available}
    remaining = n
    open_keys = sorted(key for key, count in available.items() if count > 0)
    while remaining > 0 and open_keys:
        share, extra = divmod(remaining, len(open_keys))
        given = 0
        for index, key in enumerate(open_keys):
            want = share + (1 if index < extra else 0)
            take = min(want, available[key] - quota[key])
            quota[key] += take
            given += take
        remaining -= given
        open_keys = [key for key in open_keys if quota[key] < available[key]]
        if given == 0:
            break
    return quota


def sample_pairs(
    conn: sqlite3.Connection,
    client: QdrantClient,
    *,
    topics: Sequence[str],
    now: datetime,
    n_per_bucket: Mapping[str, int] = config.EVAL_PAIRS_PER_BUCKET,
    seed: int = config.EVAL_SEED,
    window_hours: float = config.CLUSTER_WINDOW_HOURS,
) -> tuple[list[Pair], dict[str, Window]]:
    """A stratified, seeded sample of pairs from each topic's window ending at ``now``.

    ``n_per_bucket`` is the total per bucket over all topics, split with
    ``allocate``; a bucket with fewer pairs than asked gives all it has (and
    says so in the log). Same data + same seed = same pairs: candidates are
    sorted before sampling and each (bucket, topic) draws from its own
    ``random.Random`` seeded from ``seed``, so adding a topic doesn't
    reshuffle the others.

    Returns ``(pairs, windows)``, pairs in a seeded shuffled order; ``windows`` maps topic -> ``Window``, so
    the caller can record each window's end and size.
    """
    _check_aware(now)
    windows = {topic: load_window(conn, client, topic, end=now, window_hours=window_hours) for topic in topics}
    by_bucket: dict[str, dict[str, list[Pair]]] = {bucket: {t: [] for t in topics} for bucket in BUCKETS}
    for topic, window in windows.items():
        for pair in window_pairs(window):
            by_bucket[pair.bucket][topic].append(pair)

    sampled: list[Pair] = []
    for bucket in BUCKETS:
        wanted = n_per_bucket.get(bucket, 0)
        available = {t: len(by_bucket[bucket][t]) for t in topics}
        quota = allocate(wanted, available)
        if sum(quota.values()) < wanted:
            logger.info("bucket %s: %d pairs asked, only %d exist", bucket, wanted, sum(available.values()))
        for topic in topics:
            rng = random.Random(f"{seed}:{bucket}:{topic}")
            sampled.extend(rng.sample(by_bucket[bucket][topic], quota[topic]))
        logger.info("bucket %s: sampled %s (available %s)", bucket, quota, available)
    # Shuffled (seeded) so each labelling batch mixes buckets and topics: a
    # batch of 30 near-duplicates in a row invites the model to anchor on
    # "these are all the same" instead of judging each pair.
    sampled.sort(key=lambda p: (p.topic, p.a_id, p.b_id))
    random.Random(f"{seed}:order").shuffle(sampled)
    return sampled, windows
