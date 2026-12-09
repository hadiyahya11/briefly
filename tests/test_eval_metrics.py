"""Tests for briefly.eval.metrics: full-window sweep, P/R/F, plateau-middle threshold, tables."""
import numpy as np
import pytest

from briefly.cluster.clustering import cluster_labels
from briefly.eval.metrics import (
    ThresholdResult,
    agreement,
    best_threshold,
    bucket_distribution,
    default_thresholds,
    fmt_metric,
    format_table,
    label_sources,
    sweep,
    window_key,
)
from briefly.eval.pairs import Window, distance_matrix
from eval_helpers import NOW, at_angle, record

END = "2026-12-08T12:00:00+00:00"


def window(ids, angles, topic="ai"):
    return Window(topic=topic, end=NOW, ids=tuple(ids), vectors=np.stack([at_angle(a) for a in angles]))


def windows_of(*ws):
    return {(w.topic, END): w for w in ws}


def merged_alone(win, a, b, threshold):
    """What clustering only the two articles would say."""
    i, j = win.ids.index(a), win.ids.index(b)
    labels = cluster_labels(win.vectors[[i, j]], threshold)
    return bool(labels[0] == labels[1])


# --- ThresholdResult ---------------------------------------------------------


def test_threshold_result_metrics_from_counts():
    r = ThresholdResult(threshold=0.2, tp=3, fp=1, fn=2, tn=4)

    assert r.precision == pytest.approx(0.75)
    assert r.recall == pytest.approx(0.6)
    assert r.f1 == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert r.f05 == pytest.approx(1.25 * 0.75 * 0.6 / (0.25 * 0.75 + 0.6))
    assert (r.n_pos, r.n_neg) == (5, 5)


def test_f05_weights_precision_more_than_f1():
    precise = ThresholdResult(threshold=0.2, tp=2, fp=0, fn=4, tn=0)

    assert precise.f05 > precise.f1


def test_precision_none_when_nothing_merged():
    r = ThresholdResult(threshold=0.2, tp=0, fp=0, fn=3, tn=5)

    assert r.precision is None
    assert r.recall == 0.0
    assert r.f1 == 0.0
    assert r.f05 == 0.0


def test_recall_none_when_no_gold_positive():
    r = ThresholdResult(threshold=0.2, tp=0, fp=2, fn=0, tn=5)

    assert r.recall is None
    assert r.precision == 0.0
    assert r.f05 == 0.0


def test_f_scores_none_when_no_positive_at_all():
    r = ThresholdResult(threshold=0.2, tp=0, fp=0, fn=0, tn=7)

    assert (r.precision, r.recall, r.f1, r.f05) == (None, None, None, None)


def test_perfect_scores():
    r = ThresholdResult(threshold=0.2, tp=4, fp=0, fn=0, tn=3)

    assert (r.precision, r.recall, r.f1, r.f05) == (1.0, 1.0, 1.0, 1.0)


# --- default_thresholds ------------------------------------------------------


def test_default_thresholds_inclusive_and_rounded():
    values = default_thresholds((0.10, 0.35, 0.01))

    assert len(values) == 26
    assert values[0] == 0.10
    assert values[-1] == 0.35
    assert 0.2 in values  # exact, no 0.20000000000000004 drift
    assert values == sorted(values)


def test_default_thresholds_from_config_includes_current():
    from briefly import config

    assert config.CLUSTER_DISTANCE_THRESHOLD in default_thresholds()


# --- sweep -------------------------------------------------------------------


def test_sweep_confusion_counts():
    # two tight groups: {1, 2} around 0 degrees and {3, 4} around 90 degrees
    win = window([1, 2, 3, 4], [0, 5, 90, 95])
    records = [
        record(1, 2, llm_label=True),   # merged, same story -> TP
        record(1, 3, llm_label=True),   # apart, same story -> FN
        record(3, 4, llm_label=False),  # merged, different -> FP
        record(2, 4, llm_label=False),  # apart, different -> TN
        record(2, 3, llm_label=False),  # apart, different -> TN
    ]

    (result,) = sweep(records, [0.2], windows=windows_of(win))

    assert (result.tp, result.fp, result.fn, result.tn, result.skipped) == (1, 1, 1, 2, 0)
    assert result.threshold == 0.2


def test_sweep_uses_human_label_over_llm_label():
    win = window([1, 2], [0, 5])

    (result,) = sweep([record(1, 2, llm_label=False, human_label=True)], [0.2], windows=windows_of(win))

    assert (result.tp, result.fp) == (1, 0)


def test_sweep_ignores_pairs_without_gold_label():
    win = window([1, 2], [0, 5])

    (result,) = sweep([record(1, 2, llm_label=None)], [0.2], windows=windows_of(win))

    assert (result.tp, result.fp, result.fn, result.tn, result.skipped) == (0, 0, 0, 0, 0)


def test_sweep_one_result_per_threshold_in_order():
    win = window([1, 2], [0, 40])  # distance 0.234
    records = [record(1, 2, llm_label=True)]

    results = sweep(records, [0.1, 0.2, 0.3], windows=windows_of(win))

    assert [r.threshold for r in results] == [0.1, 0.2, 0.3]
    assert [(r.tp, r.fn) for r in results] == [(0, 1), (0, 1), (1, 0)]


def test_sweep_full_window_merges_a_pair_that_alone_stays_apart():
    """A and B (d = 0.25) join through C (d ~ 0.065 to each): average linkage merges {A, C} with B.

    {A, C} -> B averages (0.25 + 0.065) / 2 ~ 0.157 < 0.2, while A-B alone is 0.25 > 0.2.
    """
    theta = np.degrees(np.arccos(0.75))  # cosine distance 0.25
    win = window([1, 2, 3], [0, theta, theta / 2])
    assert distance_matrix(win.vectors)[0, 1] == pytest.approx(0.25, abs=1e-4)
    assert merged_alone(win, 1, 2, 0.2) is False

    (result,) = sweep([record(1, 2, llm_label=True)], [0.2], windows=windows_of(win))

    assert (result.tp, result.fn) == (1, 0)


def test_sweep_full_window_splits_a_pair_that_alone_would_merge():
    """A and B (d = 0.15) each first join a twin on their far side; the group average is ~0.26 > 0.2."""
    theta = np.degrees(np.arccos(0.85))  # cosine distance 0.15
    win = window([1, 2, 3, 4], [0, theta, -10, theta + 10])
    assert merged_alone(win, 1, 2, 0.2) is True

    (result,) = sweep([record(1, 2, llm_label=True)], [0.2], windows=windows_of(win))

    assert (result.tp, result.fn) == (0, 1)


def test_sweep_window_order_is_kept_from_window_ids():
    """Positions come from window.ids, not from sorted ids."""
    win = window([9, 3, 5], [0, 90, 3])  # 9 and 5 are close, 3 is far

    (result,) = sweep(
        [record(5, 9, llm_label=True), record(3, 5, llm_label=False)], [0.2], windows=windows_of(win)
    )

    assert (result.tp, result.tn) == (1, 1)


def test_sweep_missing_window_counts_skipped():
    records = [record(1, 2, topic="science"), record(3, 4, topic="science", llm_label=False)]

    (result,) = sweep(records, [0.2], windows=windows_of(window([1, 2], [0, 5])))

    assert result.skipped == 2
    assert (result.tp, result.fp, result.fn, result.tn) == (0, 0, 0, 0)


def test_sweep_article_missing_from_window_counts_skipped():
    win = window([1, 2], [0, 5])

    (result,) = sweep([record(1, 2), record(1, 99)], [0.2], windows=windows_of(win))

    assert result.skipped == 1
    assert result.tp == 1


def test_sweep_window_end_must_match():
    win = window([1, 2], [0, 5])

    (result,) = sweep([record(1, 2, window_end="2026-12-07T12:00:00+00:00")], [0.2], windows=windows_of(win))

    assert result.skipped == 1


def test_sweep_windows_scored_separately_per_topic():
    ai = window([1, 2], [0, 5], topic="ai")
    sci = window([1, 2], [0, 90], topic="science")  # same ids, different window
    records = [record(1, 2, topic="ai", llm_label=True), record(1, 2, topic="science", llm_label=True)]

    (result,) = sweep(records, [0.2], windows=windows_of(ai, sci))

    assert (result.tp, result.fn) == (1, 1)


def test_window_key_is_topic_and_end():
    assert window_key(record(topic="sports", window_end=END)) == ("sports", END)


# --- best_threshold ----------------------------------------------------------

TOP = dict(tp=1, fp=0, fn=0, tn=0)    # f05 = 1.0
LOW = dict(tp=1, fp=1, fn=0, tn=0)    # f05 < 1
NONE = dict(tp=0, fp=0, fn=0, tn=3)   # f05 None


def results_of(*kinds):
    return [ThresholdResult(threshold=round(0.1 + 0.01 * k, 2), **kind) for k, kind in enumerate(kinds)]


def test_best_threshold_middle_of_longest_tie_run():
    results = results_of(LOW, TOP, TOP, LOW, TOP, TOP, TOP, LOW)

    assert best_threshold(results) is results[5]


def test_best_threshold_equal_length_runs_takes_lowest_run():
    results = results_of(TOP, TOP, TOP, LOW, TOP, TOP, TOP)

    assert best_threshold(results) is results[1]


def test_best_threshold_even_run_takes_lower_middle():
    results = results_of(LOW, TOP, TOP, TOP, TOP, LOW)

    assert best_threshold(results) is results[2]


def test_best_threshold_none_breaks_a_run():
    results = results_of(TOP, NONE, TOP, TOP, LOW)

    assert best_threshold(results) is results[2]  # run [2, 3], lower middle


def test_best_threshold_never_lands_between_two_plateaus():
    results = results_of(TOP, LOW, LOW, LOW, TOP)

    assert best_threshold(results) is results[0]


def test_best_threshold_single_best():
    results = results_of(LOW, TOP, LOW)

    assert best_threshold(results) is results[1]


def test_best_threshold_none_when_metric_undefined_everywhere():
    assert best_threshold(results_of(NONE, NONE)) is None
    assert best_threshold([]) is None


def test_best_threshold_other_metric():
    results = [
        ThresholdResult(threshold=0.1, tp=1, fp=0, fn=3, tn=0),  # recall 0.25
        ThresholdResult(threshold=0.2, tp=4, fp=5, fn=0, tn=0),  # recall 1.0
    ]

    assert best_threshold(results, "recall") is results[1]
    assert best_threshold(results, "precision") is results[0]


def test_best_threshold_none_when_positives_exist_but_none_is_merged():
    """F = 0 at every threshold (positives, never a true positive): no threshold is recommended."""
    results = results_of(dict(tp=0, fp=1, fn=1, tn=0), dict(tp=0, fp=1, fn=1, tn=0))

    assert best_threshold(results) is None


# --- agreement / label_sources / bucket_distribution -------------------------


def test_agreement_counts_reviewed_pairs_where_human_kept_llm_label():
    records = [
        record(llm_label=True, human_label=True),
        record(llm_label=False, human_label=False),
        record(llm_label=True, human_label=False),
        record(llm_label=True, human_label=None),   # not reviewed
        record(llm_label=None, human_label=True),   # no LLM label to agree with
    ]

    assert agreement(records) == (2, 3)


def test_agreement_no_reviewed_pairs():
    assert agreement([record()]) == (0, 0)


def test_label_sources():
    records = [record(human_label=False), record(), record(llm_label=None), record(llm_label=None, human_label=True)]

    assert label_sources(records) == {"human": 2, "llm": 1, "unlabeled": 1}


def test_bucket_distribution_counts_gold_per_bucket():
    records = [
        record(distance=0.1, llm_label=True),
        record(distance=0.1, llm_label=True, human_label=False),
        record(distance=0.25, llm_label=None),
        record(distance=0.5, llm_label=False),
    ]

    table = bucket_distribution(records)

    assert table == {
        "close": {"same": 1, "different": 1},
        "borderline": {"unlabeled": 1},
        "far": {"different": 1},
    }


# --- formatting --------------------------------------------------------------


@pytest.mark.parametrize("value, text", [(None, "  —  "), (0.0, "0.000"), (2 / 3, "0.667"), (1.0, "1.000")])
def test_fmt_metric(value, text):
    assert fmt_metric(value) == text


def table_results():
    return [
        ThresholdResult(threshold=0.18, tp=1, fp=1, fn=1, tn=2),
        ThresholdResult(threshold=0.19, tp=2, fp=0, fn=0, tn=3),  # best F0.5
        ThresholdResult(threshold=0.20, tp=2, fp=1, fn=0, tn=2),  # current
        ThresholdResult(threshold=0.21, tp=0, fp=0, fn=0, tn=5),  # metrics undefined
    ]


def test_format_table_plain_rows_and_marks():
    lines = format_table(table_results(), current=0.20).splitlines()

    assert lines[0].split() == ["threshold", "P", "R", "F1", "F0.5", "TP", "FP", "FN", "pos", "neg"]
    assert set(lines[1].replace(" ", "")) == {"-"}
    assert len(lines) == 2 + 4
    assert lines[3].endswith("best F0.5")
    assert lines[3].split()[:5] == ["0.19", "1.000", "1.000", "1.000", "1.000"]
    assert lines[4].endswith("current")
    assert "—" in lines[5]
    assert not lines[2].endswith(("current", "F0.5"))


def test_format_table_plain_columns_aligned():
    lines = format_table(table_results(), current=0.20).splitlines()

    # right-aligned numeric columns: "neg" header ends where every row's neg count ends
    end = lines[0].index("neg") + len("neg")
    assert all(line[end - 1].isdigit() for line in lines[2:])


def test_format_table_current_and_best_on_same_row():
    results = table_results()

    lines = format_table(results, current=0.19).splitlines()

    assert lines[3].endswith("current, best F0.5")


def test_format_table_no_best_mark_when_undefined():
    results = [ThresholdResult(threshold=0.2, tp=0, fp=0, fn=0, tn=1)]

    assert "best" not in format_table(results, current=0.5)


def test_format_table_markdown():
    lines = format_table(table_results(), current=0.20, markdown=True).splitlines()

    assert lines[0] == "| threshold | P | R | F1 | F0.5 | TP | FP | FN | pos | neg | note |"
    assert lines[1] == "|" + "---|" * 11
    assert len(lines) == 2 + 4
    assert all(line.startswith("| ") and line.endswith(" |") for line in [lines[0], *lines[2:]])
    assert all(line.count("|") == 12 for line in lines[2:])


def test_format_table_markdown_bolds_marked_rows_only():
    lines = format_table(table_results(), current=0.20, markdown=True).splitlines()

    assert "**0.19**" in lines[3] and "**best F0.5**" in lines[3]
    assert "**0.20**" in lines[4] and "**current**" in lines[4]
    assert "**" not in lines[2]
    assert "**" not in lines[5]


def test_best_threshold_none_when_every_defined_score_is_zero():
    results = results_of(NONE, dict(tp=0, fp=1, fn=0, tn=2), dict(tp=0, fp=2, fn=0, tn=1))

    assert best_threshold(results) is None
