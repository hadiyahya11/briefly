"""Tests for briefly.eval.review: review plan ordering and scripted y/n/s/q sessions (no real stdin)."""
import pytest

from briefly.eval.label import read_labels, write_labels
from briefly.eval.review import RANDOM_SHARE, format_pair, review_plan, run_review
from eval_helpers import add_article, record

# --- review_plan -------------------------------------------------------------


def plan_records():
    """Records whose priority is known: index -> expected rank."""
    return [
        record(1, 2, confidence="high", distance=0.5),     # 0: high, far
        record(1, 3, confidence="high", distance=0.21),    # 1: high, borderline, |d - 0.2| = 0.01
        record(1, 4, confidence="medium", distance=0.5),   # 2: medium
        record(1, 5, confidence="low", distance=0.05),     # 3: low
        record(1, 6, confidence="high", distance=0.28),    # 4: high, borderline, 0.08 off
        record(1, 7, confidence="high", distance=0.19),    # 5: high, borderline, 0.01 off (ties 1; ids decide)
        record(1, 8, confidence="high", distance=0.1),     # 6: high, close
        record(1, 9, llm_label=None, confidence=None),     # 7: no LLM label: never planned
        record(2, 3, confidence="low", distance=0.4),      # 8: low
        record(2, 4, confidence="high", distance=0.6),     # 9
        record(2, 5, confidence="high", distance=0.7),     # 10
        record(2, 6, confidence="high", distance=0.8),     # 11
    ]


def test_review_plan_priority_order_low_medium_then_borderline_closeness():
    plan = review_plan(plan_records(), n=8, threshold=0.2, seed=1)  # 6 priority + 2 random

    assert plan[:6] == [3, 8, 2, 1, 5, 4]


def test_review_plan_random_share_from_the_rest():
    records = plan_records()

    plan = review_plan(records, n=8, threshold=0.2, seed=1)

    assert len(plan) == 8
    assert round(8 * RANDOM_SHARE) == 2
    assert set(plan[6:]) <= {0, 6, 9, 10, 11}
    assert len(set(plan)) == 8


def test_review_plan_skips_pairs_without_llm_label():
    plan = review_plan(plan_records(), n=20, threshold=0.2)

    assert 7 not in plan
    assert sorted(plan) == [i for i in range(12) if i != 7]


def test_review_plan_same_plan_every_time_and_after_answers():
    records = plan_records()
    first = review_plan(records, n=8, threshold=0.2, seed=3)
    records[3] = record(1, 5, confidence="low", distance=0.05, human_label=True)
    records[0] = record(1, 2, confidence="high", distance=0.5, human_label=False)

    assert review_plan(records, n=8, threshold=0.2, seed=3) == first


def test_review_plan_random_part_depends_on_seed():
    records = plan_records() + [record(5, k, confidence="high", distance=0.9) for k in range(10, 40)]

    plans = {tuple(review_plan(records, n=8, threshold=0.2, seed=s)[6:]) for s in range(5)}

    assert len(plans) > 1


def test_review_plan_unknown_confidence_ranks_like_medium():
    records = [record(1, 2, confidence="high", distance=0.5), record(1, 3, confidence=None, distance=0.5),
               record(1, 4, confidence="low", distance=0.5)]

    assert review_plan(records, n=4, threshold=0.2)[:3] == [2, 1, 0]


def test_review_plan_empty():
    assert review_plan([], n=5) == []


# --- format_pair ---------------------------------------------------------------


def test_format_pair_shows_both_articles_and_llm_verdict(conn):
    a = add_article(conn, 1, text="Alpha body text.")
    b = add_article(conn, 2, text="Beta body text.")
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM articles")}
    rec = record(a, b, distance=0.234, a_source="BBC", a_title="Alpha", b_source="CNN", b_title="Beta",
                 llm_label=False, confidence="medium", reason="different events")

    text = format_pair(rec, rows, lead_chars=300)

    assert "[ai] distance 0.234 (borderline)" in text
    assert "A. BBC: Alpha" in text and "Alpha body text." in text
    assert "B. CNN: Beta" in text and "Beta body text." in text
    assert "LLM: DIFFERENT stories (medium): different events" in text


def test_format_pair_missing_article_and_empty_text(conn):
    a = add_article(conn, 1, text="")
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM articles")}

    text = format_pair(record(a, 999, llm_label=True), rows, lead_chars=100)

    assert "(no text)" in text
    assert "(article no longer in the database)" in text
    assert "LLM: SAME story" in text


def test_format_pair_truncates_lead(conn):
    a = add_article(conn, 1, text="word " * 200)
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM articles")}

    text = format_pair(record(a, a), rows, lead_chars=40)

    assert max(len(line) for line in text.splitlines() if "word" in line) < 60


# --- run_review ----------------------------------------------------------------


class Script:
    """Scripted answers for ``ask``; an exception instance is raised instead of returned."""

    def __init__(self, *answers, on_ask=None):
        self.answers = list(answers)
        self.prompts = []
        self.on_ask = on_ask

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.on_ask:
            self.on_ask(len(self.prompts))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture
def session(conn, tmp_path):
    """Four LLM-labelled pairs on disk; returns (records, path, plan) for n=4."""
    ids = [add_article(conn, k, text=f"text {k}") for k in range(5)]
    records = [
        record(ids[0], ids[1], confidence="low", llm_label=True, reason="reason-one"),
        record(ids[0], ids[2], confidence="medium", llm_label=False, reason="reason-two"),
        record(ids[0], ids[3], confidence="high", distance=0.21, llm_label=True, reason="reason-three"),
        record(ids[0], ids[4], confidence="high", distance=0.6, llm_label=False, reason="reason-four"),
    ]
    path = tmp_path / "labels.jsonl"
    write_labels(path, records)
    return records, path, review_plan(records, 4)


def run(conn, records, path, script, says=None):
    out = [] if says is None else says
    stats = run_review(conn, records, path, n=4, ask=script, say=out.append)
    return stats, out


def test_run_review_yes_keeps_llm_label_no_flips_it(conn, session):
    records, path, plan = session
    first, second = plan[0], plan[1]
    llm_first, llm_second = records[first].llm_label, records[second].llm_label

    stats, _ = run(conn, records, path, Script("y", "n", "q"))

    assert records[first].human_label is llm_first
    assert records[second].human_label is (not llm_second)
    assert (stats.shown, stats.agreed, stats.disagreed, stats.skipped, stats.quit) == (2, 1, 1, 0, True)


def test_run_review_answers_saved_to_file(conn, session):
    records, path, plan = session

    run(conn, records, path, Script("y", "n", "q"))

    on_disk = read_labels(path)
    assert on_disk == records
    assert sum(r.human_label is not None for r in on_disk) == 2


def test_run_review_saves_after_each_answer(conn, session):
    records, path, plan = session
    reviewed_on_disk = []

    def check(n_prompt):
        reviewed_on_disk.append(sum(r.human_label is not None for r in read_labels(path)))

    run(conn, records, path, Script("y", "n", "y", "n", on_ask=check))

    assert reviewed_on_disk == [0, 1, 2, 3]
    assert sum(r.human_label is not None for r in read_labels(path)) == 4


def test_run_review_skip_not_saved_and_shown_again_next_session(conn, session):
    records, path, plan = session

    stats, _ = run(conn, records, path, Script("s", "y", "q"))

    assert records[plan[0]].human_label is None
    assert read_labels(path)[plan[0]].human_label is None
    assert stats.skipped == 1
    _, says = run(conn, read_labels(path), path, Script("q"))
    assert "--- 1/3 ---" in says[1]
    assert records[plan[0]].reason in says[1]  # the skipped pair comes first again


def test_run_review_invalid_input_is_asked_again(conn, session):
    records, path, plan = session
    script = Script("maybe", "", "  ", "x", "Y", "q")

    stats, _ = run(conn, records, path, script)

    assert len(script.prompts) == 6
    assert records[plan[0]].human_label is records[plan[0]].llm_label
    assert stats.agreed == 1


@pytest.mark.parametrize("answer, expected", [("yes", "y"), ("No", "n"), ("  n  ", "n"), ("skip", "s")])
def test_run_review_accepts_words_and_case(conn, session, answer, expected):
    records, path, plan = session

    stats, _ = run(conn, records, path, Script(answer, "q"))

    assert (stats.agreed, stats.disagreed, stats.skipped) == (
        int(expected == "y"), int(expected == "n"), int(expected == "s"),
    )


@pytest.mark.parametrize("stop", ["q", EOFError(), KeyboardInterrupt()], ids=["q", "eof", "ctrl-c"])
def test_run_review_quit_stops_and_keeps_answers(conn, session, stop):
    records, path, plan = session

    stats, says = run(conn, records, path, Script("y", stop, "y"))

    assert stats.quit is True
    assert stats.shown == 1  # the pair on screen when quitting wasn't answered
    assert stats.agreed == 1
    assert sum(r.human_label is not None for r in read_labels(path)) == 1
    assert "Overall LLM-human agreement: 1/1 (100%)" in says[-1]


def test_run_review_quit_before_any_answer_leaves_file_untouched(conn, session):
    records, path, plan = session
    before = path.read_bytes()

    stats, _ = run(conn, records, path, Script("q"))

    assert path.read_bytes() == before
    assert (stats.shown, stats.quit) == (0, True)


def test_run_review_resume_skips_reviewed_pairs(conn, session):
    records, path, plan = session
    run(conn, records, path, Script("y", "n", "q"))

    reloaded = read_labels(path)
    script = Script("y", "y")
    stats, says = run(conn, reloaded, path, script)

    assert "2 pairs reviewed so far; 2 to go" in says[0]
    assert len(script.prompts) == 2
    assert stats.shown == 2
    assert stats.quit is False
    assert all(r.human_label is not None for r in read_labels(path))


def test_run_review_nothing_left_asks_nothing(conn, session):
    records, path, plan = session
    run(conn, records, path, Script("y", "y", "y", "y"))

    script = Script()
    stats, says = run(conn, read_labels(path), path, script)

    assert script.prompts == []
    assert stats.shown == 0
    assert "4 pairs reviewed so far; 0 to go" in says[0]


def test_run_review_agreement_summary(conn, session):
    records, path, plan = session

    stats, says = run(conn, records, path, Script("y", "n", "n", "y"))

    assert stats.quit is False
    assert (stats.agreed, stats.disagreed) == (2, 2)
    assert "This session: 2 agreed, 2 disagreed, 0 skipped" in says[-1]
    assert "Overall LLM-human agreement: 2/4 (50%)" in says[-1]


def test_run_review_agreement_n_a_when_nothing_reviewed(conn, session):
    records, path, plan = session

    _, says = run(conn, records, path, Script("s", "s", "s", "s"))

    assert "Overall LLM-human agreement: 0/0 (n/a)" in says[-1]


def test_run_review_shows_pairs_in_plan_order(conn, session):
    records, path, plan = session
    says = []

    run(conn, records, path, Script("s", "s", "s", "s"), says)

    pair_screens = [s for s in says if s.startswith("\n--- ")]
    assert len(pair_screens) == 4
    assert plan == [0, 1, 2, 3]  # low, medium, then the borderline pair, then the random one
    for screen, index in zip(pair_screens, plan):
        assert records[index].reason in screen
