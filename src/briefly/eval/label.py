"""Label article pairs "same story?" with batched LLM calls, and store them as JSONL.

Why an LLM as the labeller: hand-labelling 120 pairs takes an hour, and the
point of the eval is a *measured* threshold, not a perfect gold set. The LLM
labels everything in ~4 calls; the user then checks ~20 of them
(``review.py``), which both corrects the most doubtful labels and measures
how far the LLM can be trusted (the agreement rate).

Why JSONL rather than a SQLite table: the labels are an evaluation
artifact, not app state. One JSON object per line can be read with ``less``,
diffed, edited by hand and versioned next to the results, and nothing in the
pipeline ever queries it.
"""
import json
import logging
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from briefly import config, db
from briefly.eval.pairs import Pair, Window, bucket_of
from briefly.llm.client import FakeLLM, LLMClient, LLMError
from briefly.llm.prompts import PAIR_LABEL_SYSTEM, build_pair_prompt
from briefly.llm.schemas import PairJudgement, PairLabels

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PairLabel:
    """The LLM's verdict on one pair."""

    same_story: bool
    confidence: str  # "low" | "medium" | "high"
    reason: str
    model: str | None = None  # can differ between batches when a fallback model answered


@dataclass(frozen=True)
class LabeledPair:
    """One line of ``labels.jsonl``: a pair, its context, the LLM label and the human label.

    ``window_end`` / ``window_hours`` / ``window_size`` identify the window
    the pair was sampled from, so ``metrics`` can rebuild it and notice if it
    changed. ``llm_label`` is None when the LLM gave no usable answer;
    ``human_label`` is None until the pair is reviewed. Titles and sources are
    copied in so the file reads on its own.
    """

    a_id: int
    b_id: int
    topic: str
    distance: float
    bucket: str
    window_end: str
    window_hours: float
    window_size: int
    a_title: str
    b_title: str
    a_source: str
    b_source: str
    llm_label: bool | None = None
    confidence: str | None = None
    reason: str | None = None
    llm_model: str | None = None
    human_label: bool | None = None

    @property
    def key(self) -> tuple[int, int]:
        return (self.a_id, self.b_id)

    @property
    def gold(self) -> bool | None:
        """The label the metrics use: the human's when there is one, else the LLM's."""
        return self.human_label if self.human_label is not None else self.llm_label


# --- labelling --------------------------------------------------------------

def _batches(items: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def validate_judgements(pair_ids: Sequence[int], judgements: Sequence[PairJudgement]) -> dict[int, PairLabel]:
    """Keep the judgements whose ``pair_id`` was asked for and answered exactly once.

    A pair answered twice is dropped rather than guessed (the two answers may
    disagree, and a duplicate hints the model lost track of the ids); an
    unknown id is ignored. Both are logged. Pairs not in the result stay
    unlabelled.
    """
    asked = set(pair_ids)
    counts = Counter(j.pair_id for j in judgements)
    unknown = sorted(pid for pid in counts if pid not in asked)
    duplicated = sorted(pid for pid, n in counts.items() if n > 1 and pid in asked)
    if unknown:
        logger.warning("LLM answered unknown pair ids %s, ignored", unknown)
    if duplicated:
        logger.warning("LLM answered pair ids %s more than once, left unlabelled", duplicated)
    return {
        j.pair_id: PairLabel(same_story=j.same_story, confidence=j.confidence, reason=j.reason.strip())
        for j in judgements
        if j.pair_id in asked and counts[j.pair_id] == 1
    }


def label_pairs(
    conn: sqlite3.Connection,
    llm: LLMClient,
    pairs: Sequence[Pair],
    *,
    batch_size: int = config.EVAL_BATCH_SIZE,
    lead_chars: int = config.EVAL_LEAD_CHARS,
) -> tuple[dict[int, PairLabel], Counter]:
    """Ask ``llm`` whether each pair is the same story, ``batch_size`` pairs per call.

    Returns ``(labels, stats)``: ``labels`` maps an index into ``pairs`` to
    its label (missing = unlabelled); the index is also the ``pair_id`` the
    model sees. Stats: ``calls``, ``labeled``, ``unlabeled``,
    ``failed_batches``, ``missing_articles``. A failing batch (``LLMError``)
    is logged and its pairs stay unlabelled: the other batches still count.
    A pair whose article is no longer in SQLite isn't sent at all.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rows = {row["id"]: row for row in db.get_articles(conn, {i for p in pairs for i in (p.a_id, p.b_id)})}
    stats: Counter = Counter()
    sendable = []
    for index, pair in enumerate(pairs):
        if pair.a_id in rows and pair.b_id in rows:
            sendable.append(index)
        else:
            logger.warning("pair %d (%d, %d): article missing from SQLite, not labelled", index, pair.a_id, pair.b_id)
            stats["missing_articles"] += 1

    labels: dict[int, PairLabel] = {}
    for batch in _batches(sendable, batch_size):
        prompt = build_pair_prompt(
            [(i, rows[pairs[i].a_id], rows[pairs[i].b_id]) for i in batch], max_chars=lead_chars
        )
        stats["calls"] += 1
        try:
            answer = llm.generate(prompt, PairLabels, system=PAIR_LABEL_SYSTEM)
        except LLMError as exc:
            logger.error("labelling batch of pairs %d-%d failed, left unlabelled: %s", batch[0], batch[-1], exc)
            stats["failed_batches"] += 1
            continue
        got = {i: replace(label, model=llm.last_model) for i, label in validate_judgements(batch, answer.labels).items()}
        if len(got) < len(batch):
            logger.warning("batch %d-%d: %d of %d pairs labelled", batch[0], batch[-1], len(got), len(batch))
        labels.update(got)
    stats["labeled"] = len(labels)
    stats["unlabeled"] = len(pairs) - len(labels)
    return labels, stats


def make_records(
    conn: sqlite3.Connection,
    pairs: Sequence[Pair],
    labels: dict[int, PairLabel],
    windows: dict[str, Window],
    *,
    window_hours: float = config.CLUSTER_WINDOW_HOURS,
) -> list[LabeledPair]:
    """One ``LabeledPair`` per pair (labelled or not), in ``pairs`` order."""
    rows = {row["id"]: row for row in db.get_articles(conn, {i for p in pairs for i in (p.a_id, p.b_id)})}
    records = []
    for index, pair in enumerate(pairs):
        a, b, label, window = rows.get(pair.a_id), rows.get(pair.b_id), labels.get(index), windows[pair.topic]
        records.append(
            LabeledPair(
                a_id=pair.a_id,
                b_id=pair.b_id,
                topic=pair.topic,
                distance=pair.distance,
                bucket=pair.bucket,
                window_end=db.to_utc_iso(window.end),
                window_hours=window_hours,
                window_size=window.size,
                a_title=a["title"] if a else "",
                b_title=b["title"] if b else "",
                a_source=a["source"] if a else "",
                b_source=b["source"] if b else "",
                llm_label=label.same_story if label else None,
                confidence=label.confidence if label else None,
                reason=label.reason if label else None,
                llm_model=label.model if label else None,
            )
        )
    return records


# --- JSONL storage ------------------------------------------------------------

def write_labels(path: Path, records: Iterable[LabeledPair]) -> None:
    """Write ``records`` as JSONL, atomically (temp file + rename).

    The review rewrites the file after every answer; writing in place, a
    Ctrl-C mid-write would leave a truncated file and lose every label.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            # on disk before the rename, so a crash can't leave a renamed but empty file
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:  # incl. KeyboardInterrupt: don't leave a stray .tmp behind
        tmp.unlink(missing_ok=True)
        raise


def _from_dict(data: dict[str, Any]) -> LabeledPair:
    if not isinstance(data, dict):  # valid JSON but not an object, e.g. [] or null after a hand edit
        raise TypeError(f"expected a JSON object, got {type(data).__name__}")
    known = LabeledPair.__dataclass_fields__
    fields = {k: v for k, v in data.items() if k in known}
    # the bucket is derived from the distance; recompute it if a hand edit left it out or blank
    if not fields.get("bucket") and "distance" in fields:
        fields["bucket"] = bucket_of(fields["distance"])
    return LabeledPair(**fields)


def read_labels(path: Path) -> list[LabeledPair]:
    """The records of a ``labels.jsonl`` file; blank lines are skipped.

    Raises:
        ValueError: a line isn't valid JSON or lacks a required field
            (with the line number, since the file can be hand-edited).
    """
    records = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(_from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: bad record: {exc}") from exc
    return records


# --- offline fake ---------------------------------------------------------------

_PAIR_RE = re.compile(r'<pair id="(\d+)">(.*?)</pair>', re.DOTALL)
_TITLE_RE = re.compile(r"^Title: (.*)$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]{4,}")


def _title_overlap(a: str, b: str) -> float:
    words_a, words_b = set(_WORD_RE.findall(a.lower())), set(_WORD_RE.findall(b.lower()))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def echo_labels(prompt: str, schema: type, system: str) -> PairLabels:
    """A deterministic fake labeller (for ``--fake``): same story if the titles overlap enough.

    Jaccard overlap of title words (4+ letters) >= 0.25. Crude, but it gives
    a mix of positives and negatives, so the whole sample -> label -> report
    path runs offline.
    """
    labels = []
    for pair_id, body in _PAIR_RE.findall(prompt):
        titles = _TITLE_RE.findall(body)
        overlap = _title_overlap(*titles) if len(titles) == 2 else 0.0
        labels.append(
            PairJudgement(
                pair_id=int(pair_id),
                same_story=overlap >= 0.25,
                confidence="low",
                reason=f"offline fake: title overlap {overlap:.2f}",
            )
        )
    return PairLabels(labels=labels)


def fake_label_llm() -> FakeLLM:
    """A ``FakeLLM`` that answers labelling prompts with ``echo_labels``."""
    return FakeLLM(echo_labels, model="fake-title-overlap")
