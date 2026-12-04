"""Command line for the vector index.

    python -m briefly.index                      # index new articles
    python -m briefly.index --rebuild            # drop the index and re-embed everything
    python -m briefly.index --search "text" [--mode hybrid|dense|sparse] [--topic ai] [--limit 10]

All the logic lives in ``store.py`` and ``db.py``; this file parses arguments,
opens and closes the SQLite connection and the Qdrant client, and prints.
"""
import argparse
import logging
import sqlite3
import sys
import time
from typing import get_args

from briefly import db
from briefly.index.store import (
    SearchHit,
    SearchMode,
    count_points,
    get_client,
    hybrid_search,
    index_pending,
    reset_collection,
)
from briefly.sources import load_sources

logger = logging.getLogger("briefly.index")

TITLE_WIDTH = 70


def format_hits(hits: list[SearchHit], rows: list[sqlite3.Row]) -> str:
    """One line per hit (rank, score, source, date, title), the URL indented below.

    ``rows`` are the articles for the hits (from ``db.get_articles``); a hit
    whose article is missing from SQLite is skipped, keeping its original rank
    number so a gap shows something was dropped.
    """
    if not hits:
        return "no results"
    rows_by_id = {row["id"]: row for row in rows}
    lines = []
    for rank, hit in enumerate(hits, start=1):
        row = rows_by_id.get(hit.id)
        if row is None:
            continue
        title = row["title"]
        if len(title) > TITLE_WIDTH:
            title = title[: TITLE_WIDTH - 1] + "…"
        lines.append(
            f"{rank:>2}. {hit.score:.3f}  {hit.source:<22} {hit.published_at:%Y-%m-%d}  {title}"
        )
        lines.append(f"    {row['url']}")
    if not lines:  # hits whose articles aren't in SQLite: the two stores have drifted apart
        return "no results (search hits not found in SQLite; try --rebuild)"
    return "\n".join(lines)


def check_consistency(conn: sqlite3.Connection, points: int) -> None:
    """Warn when SQLite and Qdrant disagree on how many articles are indexed."""
    embedded = db.count_embedded(conn)
    if embedded != points:
        logger.warning(
            "out of sync: SQLite marks %d articles as embedded but Qdrant has %d points; "
            "run with --rebuild to re-index from SQLite",
            embedded, points,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m briefly.index",
        description="Embed new articles into the Qdrant index, or search it.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rebuild", action="store_true", help="drop the index and re-embed every article")
    action.add_argument("--search", metavar="TEXT", help="search the index instead of indexing")
    parser.add_argument("--mode", choices=get_args(SearchMode), default="hybrid", help="search mode (default: hybrid)")
    parser.add_argument("--topic", choices=[t.key for t in load_sources()], help="restrict the search to one topic")
    parser.add_argument("--limit", type=int, default=10, help="number of search results (default: 10)")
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

        if args.search is not None:
            hits = hybrid_search(client, args.search, topic=args.topic, limit=args.limit, mode=args.mode)
            print(format_hits(hits, db.get_articles(conn, [h.id for h in hits])))
            return

        if args.rebuild:
            reset_collection(client)
            with conn:
                reset = db.reset_embedded(conn)
            logger.info("index dropped; %d articles will be re-embedded", reset)

        start = time.perf_counter()
        indexed = index_pending(conn, client)
        points = count_points(client)
        pending = len(db.articles_to_embed(conn))
        print(f"indexed {indexed} articles in {time.perf_counter() - start:.1f} s")
        print(f"Qdrant: {points} points · SQLite: {db.count_embedded(conn)} embedded, {pending} pending")
        check_consistency(conn, points)
    finally:
        conn.close()
        client.close()


if __name__ == "__main__":
    sys.exit(main())
