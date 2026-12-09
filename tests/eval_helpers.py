"""Plain helpers shared by the tests of briefly.eval (hand-built vectors, articles, records)."""
from datetime import datetime, timedelta, timezone

import numpy as np
from qdrant_client import models

from briefly import config, db
from briefly.eval.label import LabeledPair
from briefly.eval.pairs import bucket_of
from briefly.index import store

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def vec(*components, dim=config.DENSE_DIM):
    """A float32 vector of length ``dim`` starting with ``components``, the rest zeros."""
    v = np.zeros(dim, dtype=np.float32)
    v[: len(components)] = components
    return v


def at_angle(degrees):
    """A unit vector in the first plane; two of them have cosine distance 1 - cos(angle difference)."""
    rad = np.radians(degrees)
    return vec(np.cos(rad), np.sin(rad))


def add_article(conn, n, *, hours_ago=1.0, topic="ai", source=None, title=None, text="",
                fetched_at=None, now=NOW):
    """Insert article ``n`` published ``hours_ago`` before ``now``; return its SQLite id."""
    with conn:
        db.insert_article(
            conn, url=f"https://example.com/{topic}/{n}", content_hash=f"hash-{topic}-{n}", topic=topic,
            source=source or f"Outlet {n}", title=title or f"Story {n}", text=text,
            published_at=now - timedelta(hours=hours_ago),
            fetched_at=fetched_at or now - timedelta(hours=hours_ago),
        )
    return conn.execute(
        "SELECT id FROM articles WHERE url = ?", (f"https://example.com/{topic}/{n}",)
    ).fetchone()["id"]


def upsert(client, vectors):
    """Upsert {id: dense vector} into the articles collection (created if needed)."""
    store.ensure_collection(client)
    client.upsert(
        collection_name=config.COLLECTION,
        points=[
            models.PointStruct(id=i, vector={store.DENSE_VECTOR: np.asarray(v).tolist()}, payload={})
            for i, v in vectors.items()
        ],
    )


def record(a_id=1, b_id=2, *, topic="ai", distance=0.2, bucket=None, window_end=None,
           window_hours=36.0, window_size=10, llm_label=True, confidence="high", reason="r",
           llm_model="fake", human_label=None, a_title="Title A", b_title="Title B",
           a_source="A", b_source="B"):
    """A LabeledPair with sensible defaults."""
    return LabeledPair(
        a_id=a_id, b_id=b_id, topic=topic, distance=distance,
        bucket=bucket if bucket is not None else bucket_of(distance),
        window_end=window_end or db.to_utc_iso(NOW), window_hours=window_hours, window_size=window_size,
        a_title=a_title, b_title=b_title, a_source=a_source, b_source=b_source,
        llm_label=llm_label, confidence=confidence, reason=reason, llm_model=llm_model,
        human_label=human_label,
    )
