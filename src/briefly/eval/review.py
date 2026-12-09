"""Interactive review: the user confirms or corrects ~20 LLM labels by hand.

Which pairs: the ones where a human check is worth the most, in order

1. **low-confidence** LLM labels, then medium ones (the LLM says it's unsure),
2. **borderline** distances, closest to the current threshold first (the
   labels that decide the threshold),
3. a few **random** pairs from the rest, so the agreement rate isn't only
   measured on the hardest cases (that would understate the LLM).

The plan is computed from the whole file with a fixed seed, so it's the same
every session; pairs already reviewed are skipped, which makes the review
resumable. The file is rewritten after every answer (atomically), so quitting
or Ctrl-C at any point loses nothing. There is no undo: to fix a mistyped
answer, edit that pair's ``human_label`` in the JSONL (true/false, or null to
have it asked again next session).

All I/O goes through ``ask`` / ``say`` (``input`` / ``print`` by default)
so tests can script a session.
"""
import logging
import random
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from briefly import config, db
from briefly.eval.label import LabeledPair, write_labels
from briefly.eval.metrics import agreement
from briefly.llm.prompts import article_body

logger = logging.getLogger(__name__)

CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}
RANDOM_SHARE = 0.25  # of the plan: random pairs, for an unbiased agreement estimate


@dataclass(frozen=True)
class ReviewStats:
    """What one session did."""

    shown: int
    agreed: int
    disagreed: int
    skipped: int
    quit: bool


def review_plan(
    records: Sequence[LabeledPair],
    n: int = config.EVAL_REVIEW_PAIRS,
    *,
    threshold: float = config.CLUSTER_DISTANCE_THRESHOLD,
    seed: int = config.EVAL_SEED,
) -> list[int]:
    """Indices into ``records`` of the ``n`` pairs to review, in the order to show them.

    Only pairs with an LLM label qualify (the question is "do you agree?").
    Reviewed and unreviewed pairs are planned alike, so the plan doesn't
    shift as the user answers; the session then skips the reviewed ones.
    """
    candidates = [i for i, r in enumerate(records) if r.llm_label is not None]
    n_random = round(n * RANDOM_SHARE)
    n_priority = n - n_random

    def priority(i: int) -> tuple:
        r = records[i]
        return (
            CONFIDENCE_ORDER.get(r.confidence or "", 1),
            r.bucket != "borderline",
            abs(r.distance - threshold),
            r.a_id, r.b_id,
        )

    ranked = sorted(candidates, key=priority)
    plan = ranked[:n_priority]
    rest = sorted(set(candidates) - set(plan))
    plan += random.Random(seed).sample(rest, min(n_random, len(rest)))
    return plan


def format_pair(record: LabeledPair, rows: dict[int, sqlite3.Row], *, lead_chars: int) -> str:
    """The two articles (source, title, lead) and the LLM's verdict, for the terminal."""
    lines = [f"[{record.topic}] distance {record.distance:.3f} ({record.bucket})"]
    for tag, article_id, source, title in (
        ("A", record.a_id, record.a_source, record.a_title),
        ("B", record.b_id, record.b_source, record.b_title),
    ):
        row = rows.get(article_id)
        lead = article_body(row, lead_chars) if row is not None else "(article no longer in the database)"
        lines += [f"  {tag}. {source}: {title}", f"     {lead or '(no text)'}"]
    verdict = "SAME story" if record.llm_label else "DIFFERENT stories"
    lines.append(f"  LLM: {verdict} ({record.confidence}): {record.reason}")
    return "\n".join(lines)


def run_review(
    conn: sqlite3.Connection,
    records: list[LabeledPair],
    path: Path,
    *,
    n: int = config.EVAL_REVIEW_PAIRS,
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] | None = None,
    lead_chars: int = config.EVAL_REVIEW_LEAD_CHARS,
) -> ReviewStats:
    """Show the planned pairs not reviewed yet and record the user's answers in ``path``.

    y = the LLM is right, n = it's wrong (the human label is the opposite),
    s = skip (asked again next session), q = quit. ``records`` is updated in
    place and the whole file rewritten after each y/n. EOF or Ctrl-C on the
    prompt count as quit. ``ask`` / ``say`` default to ``input`` / ``print``,
    looked up at call time (not bound as defaults), so monkeypatching
    ``builtins.input`` works.
    """
    ask = ask or input
    say = say or print
    plan = [i for i in review_plan(records, n) if records[i].human_label is None]
    done = sum(r.human_label is not None for r in records)
    say(f"{done} pairs reviewed so far; {len(plan)} to go in this session (y/n/s/q).")
    rows = {row["id"]: row for row in db.get_articles(conn, {x for i in plan for x in records[i].key})}

    shown = agreed = disagreed = skipped = 0
    quit_ = False
    for step, index in enumerate(plan, start=1):
        record = records[index]
        say(f"\n--- {step}/{len(plan)} ---\n{format_pair(record, rows, lead_chars=lead_chars)}")
        shown += 1
        answer = _ask_choice(ask)
        if answer == "q":
            quit_ = True
            shown -= 1  # shown but not answered
            break
        if answer == "s":
            skipped += 1
            continue
        human = record.llm_label if answer == "y" else not record.llm_label
        records[index] = replace(record, human_label=human)
        write_labels(path, records)
        agreed += answer == "y"
        disagreed += answer == "n"

    agree, total = agreement(records)
    rate = f"{agree / total:.0%}" if total else "n/a"
    say(f"\nThis session: {agreed} agreed, {disagreed} disagreed, {skipped} skipped. "
        f"Overall LLM-human agreement: {agree}/{total} ({rate}).")
    return ReviewStats(shown=shown, agreed=agreed, disagreed=disagreed, skipped=skipped, quit=quit_)


def _ask_choice(ask: Callable[[str], str]) -> str:
    """Prompt until the answer is y, n, s or q; EOF / Ctrl-C mean q."""
    while True:
        try:
            answer = ask("Agree with the LLM? [y]es / [n]o / [s]kip / [q]uit: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "q"
        if answer[:1] in {"y", "n", "s", "q"} and answer:
            return answer[0]
