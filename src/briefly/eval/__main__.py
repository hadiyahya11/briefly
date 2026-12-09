"""Command line for the clustering evaluation.

    python -m briefly.eval sample-label            # sample ~120 pairs, label them with Gemini (~4 calls)
    python -m briefly.eval sample-label --fake     # offline fake labeller, writes labels-fake.jsonl
    python -m briefly.eval review                  # label ~20 pairs by hand (resumable)
    python -m briefly.eval report [--markdown]     # P/R/F1/F0.5 per threshold

The logic lives in ``pairs.py``, ``label.py``, ``review.py`` and
``metrics.py``; this file parses arguments, opens and closes SQLite and
Qdrant (which it only reads), and prints. The only file it writes is the
labels JSONL.
"""
import argparse
import logging
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from briefly import config, db
from briefly.eval.label import fake_label_llm, label_pairs, make_records, read_labels, write_labels
from briefly.eval.metrics import (
    agreement,
    best_threshold,
    bucket_distribution,
    default_thresholds,
    fmt_metric,
    format_table,
    label_sources,
    sweep,
)
from briefly.eval.pairs import BUCKETS, load_window, sample_pairs
from briefly.eval.review import run_review
from briefly.index.store import get_client
from briefly.llm.client import GeminiClient, LLMError
from briefly.sources import load_sources

logger = logging.getLogger("briefly.eval")

FAKE_LABELS_FILE = config.EVAL_DIR / "labels-fake.jsonl"


def _open_qdrant(parser: argparse.ArgumentParser):
    try:
        return get_client()
    except RuntimeError as exc:
        # local Qdrant locks its folder: only one process can open it at a time
        if "already accessed" in str(exc):
            parser.exit(1, "Qdrant storage is in use by another process (the bot, or another "
                           "terminal). Stop it or wait for it to finish, then retry.\n")
        raise


def backup_labels(path: Path) -> Path:
    """Copy ``path`` to ``<name>.bak`` before ``--force`` overwrites it; warn if it holds human labels.

    Human labels cost the user's time and can't be regenerated, so an
    overwrite should never lose them silently. One backup is kept (an older
    ``.bak`` is replaced).
    """
    backup = path.with_name(path.name + ".bak")
    shutil.copy2(path, backup)
    try:
        reviewed = sum(r.human_label is not None for r in read_labels(path))
    except ValueError:  # unreadable file: the backup still has it
        reviewed = 0
    if reviewed:
        logger.warning("%s holds %d human labels; they are kept only in %s", path, reviewed, backup)
    print(f"backed up {path} to {backup}")
    return backup


def cmd_sample_label(args, parser) -> None:
    out: Path = args.labels or (FAKE_LABELS_FILE if args.fake else config.EVAL_LABELS_FILE)
    if out.exists():
        if not args.force:
            parser.exit(1, f"{out} already exists (it may hold reviewed labels); use --force to overwrite.\n")
        backup_labels(out)
    try:
        llm = fake_label_llm() if args.fake else GeminiClient()
    except LLMError as exc:  # missing API key
        parser.exit(1, f"{exc}\n")

    client = _open_qdrant(parser)
    conn = None
    try:
        conn = db.connect(args.db)
        db.init_db(conn)
        now = datetime.now(timezone.utc)
        topics = [t.key for t in load_sources()]
        pairs, windows = sample_pairs(
            conn, client, topics=topics, now=now, seed=args.seed, window_hours=args.window_hours
        )
        if not pairs:
            parser.exit(1, "no pairs to sample: are the windows empty? (run ingest and index first)\n")
        print(f"sampled {len(pairs)} pairs from windows "
              + ", ".join(f"{t}={w.size}" for t, w in windows.items()) + " articles")
        labels, stats = label_pairs(conn, llm, pairs, batch_size=args.batch_size)
        records = make_records(conn, pairs, labels, windows, window_hours=args.window_hours)
        write_labels(out, records)
    finally:
        if conn is not None:
            conn.close()
        client.close()

    print(f"wrote {len(records)} pairs to {out}")
    print(f"labelled {stats['labeled']} · unlabelled {stats['unlabeled']} · "
          f"failed batches {stats['failed_batches']} · LLM requests {llm.call_count}")
    print(format_distribution(records))
    if stats["failed_batches"]:
        sys.exit(1)


def cmd_review(args, parser) -> None:
    path: Path = args.labels or config.EVAL_LABELS_FILE
    if not path.is_file():
        parser.exit(1, f"{path}: no such file; run `python -m briefly.eval sample-label` first.\n")
    records = read_labels(path)
    conn = db.connect(args.db)
    try:
        run_review(conn, records, path, n=args.n)
    finally:
        conn.close()


def format_distribution(records) -> str:
    """Gold labels per distance bucket: same / different / unlabelled."""
    table = bucket_distribution(records)
    lines = [f"{'bucket':<11} {'pairs':>5} {'same':>5} {'diff':>5} {'unlab':>5}"]
    for bucket in BUCKETS:
        c = table.get(bucket, Counter())
        lines.append(
            f"{bucket:<11} {sum(c.values()):>5} {c['same']:>5} {c['different']:>5} {c['unlabeled']:>5}"
        )
    return "\n".join(lines)


def cmd_report(args, parser) -> None:
    path: Path = args.labels or config.EVAL_LABELS_FILE
    if not path.is_file():
        parser.exit(1, f"{path}: no such file; run `python -m briefly.eval sample-label` first.\n")
    records = read_labels(path)

    client = _open_qdrant(parser)
    conn = db.connect(args.db)
    try:
        windows = {}
        for record in records:
            key = (record.topic, record.window_end)
            if key in windows:
                continue
            end = datetime.fromisoformat(record.window_end)
            windows[key] = window = load_window(conn, client, record.topic, end=end, window_hours=record.window_hours)
            if window.size != record.window_size:
                logger.warning(
                    "%s window ending %s: %d articles now, %d when sampled (pruned or re-indexed?); "
                    "the scores may differ from the original clustering",
                    record.topic, record.window_end, window.size, record.window_size,
                )
    finally:
        conn.close()
        client.close()

    thresholds = default_thresholds()
    results = sweep(records, thresholds, windows=windows)
    sources = label_sources(records)
    agree, reviewed = agreement(records)
    models = Counter(r.llm_model for r in records if r.llm_model)

    print(f"labels: {path} · {len(records)} pairs · gold from human {sources['human']}, "
          f"LLM {sources['llm']}, unlabelled {sources['unlabeled']} · "
          f"labeller {', '.join(f'{m} ({n})' for m, n in models.items()) or 'none'}")
    if reviewed:
        print(f"LLM-human agreement: {agree}/{reviewed} ({agree / reviewed:.0%})")
    else:
        print("LLM-human agreement: no pairs reviewed yet (run `python -m briefly.eval review`)")
    print()
    print(format_distribution(records))
    print()
    print(format_table(results, current=config.CLUSTER_DISTANCE_THRESHOLD, markdown=args.markdown))
    print()
    for name, metric in (("F1", "f1"), ("F0.5", "f05")):
        best = best_threshold(results, metric)
        if best is None:
            no_positives = not results or results[0].n_pos == 0
            why = "no positive pairs" if no_positives else "no threshold merges a same-story pair"
            print(f"best {name}: undefined ({why})")
        else:
            print(f"best {name}: threshold {best.threshold:.2f} "
                  f"({name}={getattr(best, metric):.3f}, P={fmt_metric(best.precision)}, R={fmt_metric(best.recall)})")
    print(f"current CLUSTER_DISTANCE_THRESHOLD = {config.CLUSTER_DISTANCE_THRESHOLD}")
    if results and results[0].skipped:
        print(f"warning: {results[0].skipped} labelled pairs could not be scored (articles left their window)")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m briefly.eval",
        description="Evaluate the clustering threshold on LLM-labelled (and hand-checked) article pairs.",
    )
    parser.add_argument("--db", type=Path, help=f"SQLite database, must exist (default: {config.DB_PATH})")
    parser.add_argument(
        "--labels", type=Path,
        help=f"labels JSONL (default: {config.EVAL_LABELS_FILE}; {FAKE_LABELS_FILE.name} with --fake)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample-label", help="sample pairs from the current windows and label them with the LLM")
    sample.add_argument("--fake", action="store_true", help="offline fake labeller (title overlap), no API key")
    sample.add_argument("--force", action="store_true", help="overwrite an existing labels file")
    sample.add_argument("--seed", type=int, default=config.EVAL_SEED, help=f"sampling seed (default: {config.EVAL_SEED})")
    sample.add_argument(
        "--window-hours", type=float, default=config.CLUSTER_WINDOW_HOURS,
        help=f"window length (default: {config.CLUSTER_WINDOW_HOURS})",
    )
    sample.add_argument(
        "--batch-size", type=int, default=config.EVAL_BATCH_SIZE,
        help=f"pairs per LLM call (default: {config.EVAL_BATCH_SIZE})",
    )
    sample.set_defaults(handler=cmd_sample_label)

    review = sub.add_parser("review", help="confirm or correct the LLM labels by hand (y/n/s/q)")
    review.add_argument(
        "--n", type=int, default=config.EVAL_REVIEW_PAIRS,
        help=f"pairs to review in total, across sessions (default: {config.EVAL_REVIEW_PAIRS})",
    )
    review.set_defaults(handler=cmd_review)

    report = sub.add_parser("report", help="precision/recall/F1/F0.5 for each threshold")
    report.add_argument("--markdown", action="store_true", help="print the sweep as a Markdown table")
    report.set_defaults(handler=cmd_report)

    args = parser.parse_args()
    if args.db is not None and not args.db.is_file():
        parser.error(f"--db {args.db}: no such file")
    args.db = args.db or config.DB_PATH
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be at least 1")
    if getattr(args, "n", 1) < 1:
        parser.error("--n must be at least 1")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "huggingface_hub", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args.handler(args, parser)


if __name__ == "__main__":
    main()
