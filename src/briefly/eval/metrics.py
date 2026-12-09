"""Pairwise precision / recall of the clustering for a range of distance thresholds.

Pairwise metrics: each labelled pair is one binary decision, "does the
clustering put these two articles in the same cluster?", compared with the
gold label ("are they the same story?"):

* **precision** = of the pairs the clustering merges, the share that really
  are one story. A wrong merge puts two stories into one summary, so this is
  the number that matters most;
* **recall** = of the same-story pairs, the share the clustering merges. A
  miss only means a story shows fewer sources;
* **F0.5** weights precision twice as much as recall (F1 weights them
  equally), which encodes that asymmetry, so the threshold is picked by F0.5.

Gold label = the human's label when the pair was reviewed, else the LLM's
(``LabeledPair.gold``); pairs with neither are left out.
"""
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from briefly import config
from briefly.cluster.clustering import cluster_labels
from briefly.eval.label import LabeledPair
from briefly.eval.pairs import Window

logger = logging.getLogger(__name__)

WindowKey = tuple[str, str]  # (topic, window_end ISO)


@dataclass(frozen=True)
class ThresholdResult:
    """Confusion counts and metrics of one threshold. A metric with a zero denominator is None."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    skipped: int = 0  # labelled pairs that couldn't be scored (article not in its window any more)

    @property
    def n_pos(self) -> int:
        return self.tp + self.fn

    @property
    def n_neg(self) -> int:
        return self.fp + self.tn

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    def f_beta(self, beta: float) -> float | None:
        """F-beta from the counts: (1+b²)·TP / ((1+b²)·TP + b²·FN + FP); beta < 1 favours precision.

        None when there is nothing to score (no positives, predicted or gold);
        0.0 when there are positives but no true positive.
        """
        b2 = beta * beta
        denominator = (1 + b2) * self.tp + b2 * self.fn + self.fp
        return (1 + b2) * self.tp / denominator if denominator else None

    @property
    def f1(self) -> float | None:
        return self.f_beta(1.0)

    @property
    def f05(self) -> float | None:
        return self.f_beta(0.5)


def default_thresholds(spec: Sequence[float] = config.EVAL_THRESHOLDS) -> list[float]:
    """``start..stop`` inclusive by ``step``, rounded (0.1 + 0.01*k drifts in floating point)."""
    start, stop, step = spec
    count = int(round((stop - start) / step)) + 1
    return [round(start + k * step, 4) for k in range(count)]


def window_key(record: LabeledPair) -> WindowKey:
    return (record.topic, record.window_end)


def sweep(
    pairs_with_labels: Sequence[LabeledPair],
    thresholds: Sequence[float],
    *,
    windows: Mapping[WindowKey, Window],
) -> list[ThresholdResult]:
    """Score the clustering at each threshold on the labelled pairs (pure: no I/O).

    ``windows`` maps ``(topic, window_end)`` to the ``Window`` each pair was
    sampled from (``pairs.load_window``).

    **Pairs are scored inside the full-window clustering, not in isolation.**
    For each threshold, the whole window is clustered with ``cluster_labels``
    (exactly what ``cluster_topic`` does), and a pair counts as merged when
    both articles end up with the same label. Clustering just the two
    articles would be wrong because average linkage depends on everything
    else in the window:

    * two articles at distance 0.15 can end up **apart**: each may first join
      a different group, and the average distance between those groups can
      be above the threshold;
    * two articles at distance 0.25 can end up **together**: both may join
      the same group through a third article close to each, when the
      group's average distance stays below the threshold.

    So "distance < threshold" is not the clustering's decision; only the
    real run in the real window is.

    Pairs with no gold label are ignored; pairs whose window or articles are
    missing (pruned since, or re-indexed) are counted in ``skipped``.
    """
    scored = [r for r in pairs_with_labels if r.gold is not None]
    by_window: dict[WindowKey, list[LabeledPair]] = {}
    for record in scored:
        by_window.setdefault(window_key(record), []).append(record)

    results = []
    for threshold in thresholds:
        counts: Counter = Counter()
        for key, records in by_window.items():
            window = windows.get(key)
            if window is None:
                counts["skipped"] += len(records)
                continue
            position = {article_id: i for i, article_id in enumerate(window.ids)}
            labels = cluster_labels(window.vectors, threshold)
            for record in records:
                i, j = position.get(record.a_id), position.get(record.b_id)
                if i is None or j is None:
                    counts["skipped"] += 1
                    continue
                merged = bool(labels[i] == labels[j])
                outcome = ("tp" if merged else "fn") if record.gold else ("fp" if merged else "tn")
                counts[outcome] += 1
        results.append(
            ThresholdResult(
                threshold=threshold,
                tp=counts["tp"], fp=counts["fp"], fn=counts["fn"], tn=counts["tn"],
                skipped=counts["skipped"],
            )
        )
    return results


def best_threshold(results: Sequence[ThresholdResult], metric: str = "f05") -> ThresholdResult | None:
    """The result with the highest ``metric`` (``"f05"``, ``"f1"``...).

    None if the metric is undefined everywhere or its best value is 0.

    Metrics computed on ~100 pairs are flat over ranges of thresholds (the
    counts only change when some labelled pair flips). Ties are split into
    runs of consecutive thresholds (``results`` in sweep order), and the
    **middle of the longest run** is returned (the lower one on a tie): a
    threshold at the edge of a plateau sits right next to a pair whose
    decision flips, while the middle of the widest plateau is the most robust
    to a slightly different day of news. Taking the middle of all tied
    results instead could land between two separate plateaus, on a
    threshold that isn't tied at all.
    """
    values = [getattr(r, metric) for r in results]
    defined = [v for v in values if v is not None]
    if not defined:
        return None
    top = max(defined)
    if top <= 0:
        # F = 0 everywhere it's defined: no true positive at any threshold (e.g.
        # no same-story pair at all). Every threshold is equally useless, so
        # "best" would be an arbitrary pick presented as a recommendation.
        return None
    runs: list[list[ThresholdResult]] = []
    previous_tied = False
    for value, result in zip(values, results):
        tied = value is not None and bool(np.isclose(value, top))
        if tied and previous_tied:
            runs[-1].append(result)
        elif tied:
            runs.append([result])
        previous_tied = tied
    longest = max(runs, key=len)  # max keeps the first (lowest) run on equal length
    return longest[(len(longest) - 1) // 2]


def label_sources(records: Sequence[LabeledPair]) -> Counter:
    """How many gold labels come from the human, from the LLM, or are missing."""
    return Counter(
        "human" if r.human_label is not None else "llm" if r.llm_label is not None else "unlabeled"
        for r in records
    )


def agreement(records: Sequence[LabeledPair]) -> tuple[int, int]:
    """``(agreeing, reviewed)``: reviewed pairs where the human kept the LLM's label."""
    reviewed = [r for r in records if r.human_label is not None and r.llm_label is not None]
    return sum(r.human_label == r.llm_label for r in reviewed), len(reviewed)


def bucket_distribution(records: Sequence[LabeledPair]) -> dict[str, Counter]:
    """Per bucket: counts of gold ``same`` / ``different`` / ``unlabeled`` pairs."""
    table: dict[str, Counter] = {}
    for r in records:
        gold = r.gold
        table.setdefault(r.bucket, Counter())["unlabeled" if gold is None else "same" if gold else "different"] += 1
    return table


# --- formatting ----------------------------------------------------------------

def fmt_metric(value: float | None) -> str:
    return "  —  " if value is None else f"{value:.3f}"


def format_table(
    results: Sequence[ThresholdResult],
    *,
    current: float = config.CLUSTER_DISTANCE_THRESHOLD,
    markdown: bool = False,
) -> str:
    """The sweep as a plain-text (or Markdown) table; marks the current and the best-F0.5 threshold."""
    best = best_threshold(results, "f05")
    header = ["threshold", "P", "R", "F1", "F0.5", "TP", "FP", "FN", "pos", "neg", ""]
    rows = []
    for r in results:
        marks = []
        if np.isclose(r.threshold, current):
            marks.append("current")
        if best is not None and r is best:
            marks.append("best F0.5")
        rows.append([
            f"{r.threshold:.2f}", fmt_metric(r.precision), fmt_metric(r.recall), fmt_metric(r.f1), fmt_metric(r.f05),
            str(r.tp), str(r.fp), str(r.fn), str(r.n_pos), str(r.n_neg), ", ".join(marks),
        ])
    if markdown:
        lines = ["| " + " | ".join(header[:-1] + ["note"]) + " |", "|" + "---|" * len(header)]
        for row in rows:
            if row[-1]:  # bold the marked rows
                row = [f"**{cell}**" if cell else cell for cell in row]
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    widths = [max(len(header[k]), *(len(row[k]) for row in rows)) for k in range(len(header))]
    rule = ["-" * w for w in widths[:-1]] + [""]
    return "\n".join(_align(cells, widths) for cells in [header, rule, *rows])


def _align(cells: Sequence[str], widths: Sequence[int]) -> str:
    """Right-align every column but the last (the free-text note)."""
    *numbers, note = cells
    return "  ".join([cell.rjust(w) for cell, w in zip(numbers, widths)] + [note]).rstrip()
