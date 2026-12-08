"""Command line for the daily digest.

    python -m briefly.digest                       # every topic: call Gemini, save, print
    python -m briefly.digest --topic ai --stories 3
    python -m briefly.digest --topic ai --dry-run  # print the prompt only: no call, nothing saved
    python -m briefly.digest --fake                # offline: deterministic fake LLM, still saved
    python -m briefly.digest --db /tmp/copy.sqlite # work on another database file

All the logic lives in ``digest.py``; this file parses arguments, opens and
closes the SQLite connection and the Qdrant client (which it only reads), and
prints.
"""
import argparse
import logging
import sqlite3
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from briefly import config, db
from briefly.digest.digest import Digest, fake_digest_llm, prompt_articles, run_digests, select_stories
from briefly.index.store import get_client
from briefly.llm.client import GeminiClient, LLMError
from briefly.llm.prompts import DIGEST_SYSTEM, build_digest_prompt
from briefly.sources import Topic, load_sources

logger = logging.getLogger("briefly.digest")

WIDTH = 88


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent + "  ")


def format_digest(digest: Digest, label: str, rows: list[sqlite3.Row], digest_id: int | None = None) -> str:
    """A readable digest: per story the headline, summary, agree/differ bullets and sources.

    ``rows`` are the cited articles (``db.get_articles``); one missing from
    ``rows`` is simply not listed.
    """
    rows_by_id = {row["id"]: row for row in rows}
    saved = f" · saved as digest #{digest_id}" if digest_id is not None else ""
    lines = [f"== {label}: {len(digest.stories)} stories · model {digest.model}{saved}"]
    for story in digest.stories:
        lines.append("")
        lines.append(
            f"{story.rank}. {story.headline}  "
            f"[{story.cluster.n_sources} src · {story.cluster.size} art]"
        )
        lines.append(_wrap(story.summary, "   "))
        for title, items in (("Agree", story.agreements), ("Differ", story.differences)):
            if items:
                lines.append(f"   {title}:")
                lines.extend(_wrap(f"• {item}", "     ") for item in items)
        lines.append("   Sources:")
        for article_id in story.cited_ids:
            row = rows_by_id.get(article_id)
            if row is not None:
                lines.append(f"     [{article_id}] {row['source']}: {row['title']}")
    return "\n".join(lines)


def dry_run(conn: sqlite3.Connection, client, topics: list[Topic], stories: int, now: datetime) -> None:
    """Print each topic's prompt and its size; no LLM call, nothing written."""
    print(f"--- system instruction ({len(DIGEST_SYSTEM)} chars) ---\n{DIGEST_SYSTEM}")
    for topic in topics:
        selected = select_stories(conn, client, topic.key, now=now, stories=stories)
        if not selected:
            print(f"--- {topic.key}: no clusters in the window, no call would be made ---\n")
            continue
        prompt = build_digest_prompt(topic.label, [prompt_articles(rows) for _, rows in selected])
        print(f"--- {topic.key}: prompt for {len(selected)} stories ---")
        print(prompt)
        print(f"--- {topic.key}: {len(prompt)} chars (~{len(prompt) // 4} tokens) ---\n")


def main() -> None:
    all_topics = load_sources()
    parser = argparse.ArgumentParser(
        prog="python -m briefly.digest",
        description="Write each topic's digest from its top story clusters with one LLM call per topic.",
    )
    parser.add_argument("--topic", choices=[t.key for t in all_topics], help="one topic (default: all)")
    parser.add_argument(
        "--stories", type=int, default=config.STORIES_PER_TOPIC,
        help=f"stories per topic (default: {config.STORIES_PER_TOPIC})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the prompts only: no LLM call, nothing saved")
    mode.add_argument("--fake", action="store_true", help="use an offline fake LLM (no API key needed)")
    parser.add_argument(
        "--db", type=Path, help=f"SQLite database, must exist (default: {config.DB_PATH})"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args()
    if args.stories < 1:
        parser.error("--stories must be at least 1")
    # an explicit --db must exist: db.connect would silently create an empty file
    # for a typo, and the run would report "no clusters" everywhere
    if args.db is not None and not args.db.is_file():
        parser.error(f"--db {args.db}: no such file")
    db_path = args.db or config.DB_PATH

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "huggingface_hub", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    topics = [t for t in all_topics if t.key == args.topic] if args.topic else all_topics

    llm = None
    if not args.dry_run:
        try:
            llm = fake_digest_llm() if args.fake else GeminiClient()
        except LLMError as exc:  # missing API key
            parser.exit(1, f"{exc}\n")

    try:
        client = get_client()
    except RuntimeError as exc:
        # local Qdrant locks its folder: only one process can open it at a time
        if "already accessed" in str(exc):
            parser.exit(1, "Qdrant storage is in use by another process (the bot, or another "
                           "terminal). Stop it or wait for it to finish, then retry.\n")
        raise

    conn = None
    try:
        conn = db.connect(db_path)
        db.init_db(conn)
        now = datetime.now(timezone.utc)
        if args.dry_run:
            dry_run(conn, client, topics, args.stories, now)
            return

        results, stats = run_digests(conn, client, llm, topics, now=now, stories=args.stories)
        labels = {t.key: t.label for t in topics}
        for digest, digest_id in results:
            cited = [i for s in digest.stories for i in s.cited_ids]
            print(format_digest(digest, labels[digest.topic], db.get_articles(conn, cited), digest_id))
            print()
        print(
            f"topics: {stats['ok']} ok · {stats['empty']} empty · {stats['failed']} failed · "
            f"LLM calls: {llm.call_count}"
        )
        if stats["failed"]:
            sys.exit(1)
    finally:
        if conn is not None:
            conn.close()
        client.close()


if __name__ == "__main__":
    main()
