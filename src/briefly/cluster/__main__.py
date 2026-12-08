"""Command line for story clustering.

    python -m briefly.cluster                          # every topic
    python -m briefly.cluster --topic ai [--top 10]    # one topic
    python -m briefly.cluster --threshold 0.2 --stats  # try a threshold, show distance percentiles

All the logic lives in ``clustering.py``; this file parses arguments, opens and
closes the SQLite connection and the Qdrant client, and prints. It only reads:
nothing is written to SQLite or Qdrant.
"""
import argparse
import logging
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from briefly import config, db
from briefly.cluster.clustering import (
    Cluster,
    cluster_topic,
    load_vectors,
    pairwise_distance_summary,
)
from briefly.index.store import get_client
from briefly.sources import load_sources

logger = logging.getLogger("briefly.cluster")

TITLE_WIDTH = 70


def format_clusters(
    topic: str,
    clusters: list[Cluster],
    rows: list[sqlite3.Row],
    *,
    top: int = 10,
    stats: dict[int, float] | None = None,
) -> str:
    """A report for one topic: a summary header, then the ``top`` clusters with their titles.

    ``clusters`` are ranked; ``rows`` are the articles of the top clusters
    (from ``db.get_articles``). An article missing from ``rows`` is skipped.
    ``stats`` (from ``pairwise_distance_summary``) adds a line of percentiles.
    """
    n_articles = sum(c.size for c in clusters)
    multi = sum(1 for c in clusters if c.n_sources >= 2)
    singletons = sum(1 for c in clusters if c.size == 1)
    share = singletons / len(clusters) if clusters else 0.0
    lines = [
        f"== {topic}: {n_articles} articles · {len(clusters)} clusters · "
        f"{multi} with ≥2 sources · {share:.0%} singletons"
    ]
    if stats:
        lines.append(
            "   cosine distance percentiles: "
            + "  ".join(f"p{p}={d:.3f}" for p, d in stats.items())
        )

    rows_by_id = {row["id"]: row for row in rows}
    for rank, cluster in enumerate(clusters[:top], start=1):
        lines.append(
            f"#{rank:<3} {cluster.n_sources} src · {cluster.size} art · "
            f"latest {cluster.latest:%Y-%m-%d %H:%M}"
        )
        for article_id in cluster.article_ids:
            row = rows_by_id.get(article_id)
            if row is None:
                continue
            title = row["title"]
            if len(title) > TITLE_WIDTH:
                title = title[: TITLE_WIDTH - 1] + "…"
            lines.append(f"      {row['source']:<22} {title}")
    return "\n".join(lines)


def distance_stats(
    conn: sqlite3.Connection, client, topic: str, now: datetime, window_hours: float
) -> dict[int, float]:
    """Distance percentiles over the same window that clustering uses."""
    rows = db.articles_in_window(conn, topic, now - timedelta(hours=window_hours))
    vectors = load_vectors(client, (row["id"] for row in rows))
    if len(vectors) < 2:
        return {}
    return pairwise_distance_summary(np.stack(list(vectors.values())))


def main() -> None:
    topic_keys = [t.key for t in load_sources()]
    parser = argparse.ArgumentParser(
        prog="python -m briefly.cluster",
        description="Group each topic's recent articles into stories and show the top ones.",
    )
    parser.add_argument("--topic", choices=topic_keys, help="cluster one topic (default: all)")
    parser.add_argument(
        "--threshold", type=float, default=config.CLUSTER_DISTANCE_THRESHOLD,
        help=f"cosine distance threshold (default: {config.CLUSTER_DISTANCE_THRESHOLD})",
    )
    parser.add_argument(
        "--window-hours", type=float, default=config.CLUSTER_WINDOW_HOURS,
        help=f"look back this many hours (default: {config.CLUSTER_WINDOW_HOURS})",
    )
    parser.add_argument("--top", type=int, default=10, help="clusters to show per topic (default: 10)")
    parser.add_argument("--stats", action="store_true", help="also print pairwise distance percentiles")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        client = get_client()
    except RuntimeError as exc:
        # local Qdrant locks its folder: only one process can open it at a time
        if "already accessed" in str(exc):
            parser.exit(1, "Qdrant storage is in use by another process (the bot, or another "
                           "terminal). Stop it or wait for it to finish, then retry.\n")
        raise

    conn = db.connect()
    try:
        db.init_db(conn)
        now = datetime.now(timezone.utc)  # one "now" so every topic uses the same window
        topics = [args.topic] if args.topic else topic_keys
        reports = []
        for topic in topics:
            clusters = cluster_topic(
                conn, client, topic, now=now, window_hours=args.window_hours, threshold=args.threshold
            )
            shown = [i for c in clusters[: args.top] for i in c.article_ids]
            stats = distance_stats(conn, client, topic, now, args.window_hours) if args.stats else None
            reports.append(
                format_clusters(topic, clusters, db.get_articles(conn, shown), top=args.top, stats=stats)
            )
        print("\n\n".join(reports))
    finally:
        conn.close()
        client.close()


if __name__ == "__main__":
    sys.exit(main())
