"""Command line for ingestion: ``python -m briefly.ingest [--topic ai] [-v]``.

Fetches the feeds, stores new articles in data/briefly.sqlite and prints a
per-source report. All the logic lives in ``fetch.py``; this file only parses
arguments, sets up logging and formats the output.
"""
import argparse
import logging
from collections import Counter

from briefly import db
from briefly.ingest.fetch import Stats, ingest_all
from briefly.sources import load_sources

# report columns, in funnel order: (stats key, header)
COLUMNS = (
    ("entries", "entries"),
    ("skipped_old_or_invalid", "old/inv"),
    ("known", "known"),
    ("new", "new"),
    ("duplicate", "dup"),
    ("no_text", "no_text"),
    ("short_text", "short"),
)


def format_report(stats: Stats) -> str:
    """Render the stats as a table: one row per (topic, source), then a TOTAL row."""
    header = f"{'topic':<9}{'source':<24}" + "".join(f"{title:>9}" for _, title in COLUMNS)
    lines = [header, "-" * len(header)]
    for topic, source in sorted(stats):
        counts = stats[(topic, source)]
        lines.append(f"{topic:<9}{source:<24}" + "".join(f"{counts[key]:>9}" for key, _ in COLUMNS))

    totals = sum(stats.values(), Counter())
    lines.append("-" * len(header))
    lines.append(f"{'TOTAL':<33}" + "".join(f"{totals[key]:>9}" for key, _ in COLUMNS))
    return "\n".join(lines)


def main() -> None:
    topics = load_sources()

    parser = argparse.ArgumentParser(
        prog="python -m briefly.ingest",
        description="Fetch the RSS feeds and store new articles.",
    )
    parser.add_argument(
        "--topic",
        choices=[t.key for t in topics],
        help="ingest only this topic (default: all topics)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # otherwise one line per request
    logging.getLogger("trafilatura").setLevel(logging.ERROR)  # warns on every page it can't extract

    if args.topic:
        topics = [t for t in topics if t.key == args.topic]

    conn = db.connect()
    try:
        db.init_db(conn)
        stats = ingest_all(conn, topics)
        print()
        print(format_report(stats))
        print()
        print("articles in database:", db.count_articles(conn))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
