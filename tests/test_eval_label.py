"""Tests for briefly.eval.label: batched LLM labelling (FakeLLM only), records and JSONL storage."""
import json
import logging
import re

import pytest

from briefly.eval import label as label_mod
from briefly.eval.label import (
    LabeledPair,
    PairLabel,
    echo_labels,
    fake_label_llm,
    label_pairs,
    make_records,
    read_labels,
    validate_judgements,
    write_labels,
)
from briefly.eval.pairs import Pair, Window
from briefly.llm.client import FakeLLM, LLMError
from briefly.llm.prompts import PAIR_LABEL_SYSTEM, build_pair_prompt
from briefly.llm.schemas import PairJudgement, PairLabels
from eval_helpers import NOW, add_article, record, vec

PAIR_ID_RE = re.compile(r'<pair id="(\d+)">')


def judgement(pair_id, same=True, confidence="high", reason="same event"):
    return PairJudgement(pair_id=pair_id, same_story=same, confidence=confidence, reason=reason)


def answer_all(same=lambda pid: pid % 2 == 0):
    """A FakeLLM responder answering every <pair> of the prompt; same_story = ``same(pair_id)``."""
    def responder(prompt, schema, system):
        return PairLabels(labels=[judgement(int(pid), same(int(pid))) for pid in PAIR_ID_RE.findall(prompt)])
    return responder


@pytest.fixture
def articles(conn):
    """Eight articles in "ai"; returns their ids."""
    return [add_article(conn, n, hours_ago=1 + n, text=f"Body of article {n}.") for n in range(8)]


def chain_pairs(ids, count):
    """``count`` pairs (ids[k], ids[k+1])."""
    return [Pair(a_id=ids[k], b_id=ids[k + 1], topic="ai", distance=0.2) for k in range(count)]


# --- validate_judgements -----------------------------------------------------


def test_validate_judgements_keeps_asked_ids_answered_once():
    labels = validate_judgements([0, 1], [judgement(0, True), judgement(1, False, "low", "  x  ")])

    assert labels == {
        0: PairLabel(same_story=True, confidence="high", reason="same event"),
        1: PairLabel(same_story=False, confidence="low", reason="x"),
    }


def test_validate_judgements_drops_duplicates_and_unknown_ids(caplog):
    with caplog.at_level(logging.WARNING, logger="briefly.eval.label"):
        labels = validate_judgements(
            [0, 1, 2],
            [judgement(0, True), judgement(0, False), judgement(99), judgement(2, False)],
        )

    assert set(labels) == {2}
    assert "unknown pair ids [99]" in caplog.text
    assert "pair ids [0] more than once" in caplog.text


def test_validate_judgements_duplicate_unknown_id_reported_as_unknown_only(caplog):
    with caplog.at_level(logging.WARNING, logger="briefly.eval.label"):
        labels = validate_judgements([0], [judgement(5), judgement(5), judgement(0)])

    assert set(labels) == {0}
    assert "more than once" not in caplog.text


# --- label_pairs -------------------------------------------------------------


@pytest.mark.parametrize("n_pairs, batch_size, calls", [(7, 3, 3), (6, 3, 2), (1, 30, 1), (7, 1, 7)])
def test_label_pairs_call_count_is_ceil_n_over_batch_size(conn, articles, n_pairs, batch_size, calls):
    llm = FakeLLM(answer_all())

    _, stats = label_pairs(conn, llm, chain_pairs(articles, n_pairs), batch_size=batch_size)

    assert llm.call_count == calls
    assert stats["calls"] == calls


def test_label_pairs_batches_carry_consecutive_pair_ids(conn, articles):
    llm = FakeLLM(answer_all())

    label_pairs(conn, llm, chain_pairs(articles, 7), batch_size=3)

    assert [PAIR_ID_RE.findall(c.prompt) for c in llm.calls] == [["0", "1", "2"], ["3", "4", "5"], ["6"]]


def test_label_pairs_maps_pair_id_back_to_pair_index(conn, articles):
    pairs = chain_pairs(articles, 5)

    labels, stats = label_pairs(conn, FakeLLM(answer_all(lambda pid: pid in {1, 4})), pairs, batch_size=2)

    assert {i: lab.same_story for i, lab in labels.items()} == {0: False, 1: True, 2: False, 3: False, 4: True}
    assert stats["labeled"] == 5
    assert stats["unlabeled"] == 0


def test_label_pairs_prompt_holds_both_articles_of_each_pair(conn, articles):
    llm = FakeLLM(answer_all())

    label_pairs(conn, llm, chain_pairs(articles, 1))

    prompt = llm.calls[0].prompt
    assert f'<article id="{articles[0]}"' in prompt
    assert f'<article id="{articles[1]}"' in prompt


def test_label_pairs_uses_pair_system_prompt_and_schema(conn, articles):
    llm = FakeLLM(answer_all())

    label_pairs(conn, llm, chain_pairs(articles, 2))

    assert llm.calls[0].system == PAIR_LABEL_SYSTEM
    assert llm.calls[0].schema is PairLabels


def test_label_pairs_lead_chars_truncates_article_text(conn):
    long_a = add_article(conn, 100, text="word " * 500)
    long_b = add_article(conn, 101, text="word " * 500)
    llm = FakeLLM(answer_all())

    label_pairs(conn, llm, [Pair(long_a, long_b, "ai", 0.2)], lead_chars=50)

    assert len(llm.calls[0].prompt) < 800


def test_label_pairs_duplicate_and_unknown_ids_leave_pairs_unlabeled(conn, articles):
    llm = FakeLLM([PairLabels(labels=[judgement(0), judgement(0, False), judgement(1), judgement(42)])])

    labels, stats = label_pairs(conn, llm, chain_pairs(articles, 3), batch_size=10)

    assert set(labels) == {1}
    assert stats["labeled"] == 1
    assert stats["unlabeled"] == 2


def test_label_pairs_failed_batch_leaves_its_pairs_unlabeled_and_is_counted(conn, articles, caplog):
    llm = FakeLLM([
        PairLabels(labels=[judgement(0), judgement(1)]),
        LLMError("quota exhausted"),
        PairLabels(labels=[judgement(4)]),
    ])

    with caplog.at_level(logging.ERROR, logger="briefly.eval.label"):
        labels, stats = label_pairs(conn, llm, chain_pairs(articles, 5), batch_size=2)

    assert set(labels) == {0, 1, 4}
    assert stats["failed_batches"] == 1
    assert stats["calls"] == 3
    assert stats["unlabeled"] == 2
    assert "quota exhausted" in caplog.text


def test_label_pairs_non_llm_error_propagates(conn, articles):
    llm = FakeLLM([RuntimeError("bug")])

    with pytest.raises(RuntimeError, match="bug"):
        label_pairs(conn, llm, chain_pairs(articles, 1))


def test_label_pairs_records_model_of_each_batch(conn, articles):
    llm = FakeLLM(answer_all(), model="gemini-test")

    labels, _ = label_pairs(conn, llm, chain_pairs(articles, 3))

    assert {lab.model for lab in labels.values()} == {"gemini-test"}


def test_label_pairs_model_can_differ_between_batches(conn, articles):
    """A fallback model answering one batch is recorded on that batch's labels only."""
    llm = FakeLLM(answer_all(), model="primary")
    real_generate = llm.generate

    def generate(prompt, schema, *, system):
        result = real_generate(prompt, schema, system=system)
        llm.last_model = "primary" if llm.call_count == 1 else "fallback"
        return result

    llm.generate = generate

    labels, _ = label_pairs(conn, llm, chain_pairs(articles, 4), batch_size=2)

    assert [labels[i].model for i in range(4)] == ["primary", "primary", "fallback", "fallback"]


def test_label_pairs_pair_with_missing_article_not_sent(conn, articles, caplog):
    pairs = chain_pairs(articles, 2) + [Pair(a_id=articles[0], b_id=9999, topic="ai", distance=0.1)]
    llm = FakeLLM(answer_all())

    with caplog.at_level(logging.WARNING, logger="briefly.eval.label"):
        labels, stats = label_pairs(conn, llm, pairs)

    assert set(labels) == {0, 1}
    assert stats["missing_articles"] == 1
    assert stats["unlabeled"] == 1
    assert PAIR_ID_RE.findall(llm.calls[0].prompt) == ["0", "1"]


def test_label_pairs_no_pairs_makes_no_call(conn):
    llm = FakeLLM(answer_all())

    labels, stats = label_pairs(conn, llm, [])

    assert labels == {}
    assert llm.call_count == 0
    assert stats["calls"] == 0


@pytest.mark.parametrize("batch_size", [0, -1])
def test_label_pairs_rejects_batch_size_below_one(conn, articles, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        label_pairs(conn, FakeLLM(answer_all()), chain_pairs(articles, 1), batch_size=batch_size)


# --- make_records ------------------------------------------------------------


def test_make_records_one_record_per_pair_in_order_with_window_context(conn):
    a = add_article(conn, 1, title="Chip rules", source="BBC")
    b = add_article(conn, 2, title="Chip export", source="Guardian")
    c = add_article(conn, 3, title="Phone", source="Verge")
    pairs = [Pair(a, b, "ai", 0.12), Pair(a, c, "ai", 0.5)]
    window = Window(topic="ai", end=NOW, ids=(a, b, c), vectors=vec(1).reshape(1, -1).repeat(3, 0))
    labels = {0: PairLabel(same_story=True, confidence="medium", reason="same rules", model="m")}

    records = make_records(conn, pairs, labels, {"ai": window}, window_hours=24)

    assert records[0] == LabeledPair(
        a_id=a, b_id=b, topic="ai", distance=0.12, bucket="close",
        window_end="2026-12-08T12:00:00+00:00", window_hours=24, window_size=3,
        a_title="Chip rules", b_title="Chip export", a_source="BBC", b_source="Guardian",
        llm_label=True, confidence="medium", reason="same rules", llm_model="m", human_label=None,
    )
    assert records[1].bucket == "far"
    assert (records[1].llm_label, records[1].confidence, records[1].reason, records[1].llm_model) == (
        None, None, None, None,
    )


def test_make_records_missing_article_gives_empty_title_and_source(conn):
    a = add_article(conn, 1)
    window = Window(topic="ai", end=NOW, ids=(a,), vectors=vec(1).reshape(1, -1))

    (rec,) = make_records(conn, [Pair(a, 9999, "ai", 0.3)], {}, {"ai": window})

    assert rec.b_title == ""
    assert rec.b_source == ""
    assert rec.a_title == "Story 1"


# --- LabeledPair -------------------------------------------------------------


@pytest.mark.parametrize(
    "llm_label, human_label, gold",
    [(True, None, True), (False, None, False), (True, False, False), (False, True, True), (None, True, True),
     (None, None, None)],
)
def test_gold_prefers_human_label(llm_label, human_label, gold):
    assert record(llm_label=llm_label, human_label=human_label).gold is gold


def test_key_is_id_pair():
    assert record(a_id=3, b_id=7).key == (3, 7)


# --- write_labels / read_labels ----------------------------------------------


def test_write_read_round_trip(tmp_path):
    records = [
        record(1, 2, llm_label=True, human_label=False, reason="naïve « quotes » ✓"),
        record(3, 4, distance=0.5, llm_label=None, confidence=None, reason=None, llm_model=None),
    ]
    path = tmp_path / "labels.jsonl"

    write_labels(path, records)

    assert read_labels(path) == records


def test_write_labels_one_json_object_per_line_unescaped(tmp_path):
    path = tmp_path / "labels.jsonl"

    write_labels(path, [record(reason="café"), record(3, 4)])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["a_id"] == 1
    assert "café" in lines[0]


def test_write_labels_creates_parent_dirs(tmp_path):
    path = tmp_path / "eval" / "nested" / "labels.jsonl"

    write_labels(path, [record()])

    assert path.is_file()


def test_write_labels_replaces_existing_file_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "labels.jsonl"
    write_labels(path, [record(1, 2), record(3, 4)])

    write_labels(path, [record(5, 6)])

    assert [r.key for r in read_labels(path)] == [(5, 6)]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("error", [RuntimeError("disk full"), KeyboardInterrupt()])
def test_write_labels_error_mid_write_keeps_old_file_and_removes_tmp(tmp_path, error):
    path = tmp_path / "labels.jsonl"
    write_labels(path, [record(1, 2)])
    before = path.read_bytes()

    def failing():
        yield record(5, 6)
        raise error

    with pytest.raises(type(error)):
        write_labels(path, failing())

    assert path.read_bytes() == before
    assert not (tmp_path / "labels.jsonl.tmp").exists()
    assert list(tmp_path.iterdir()) == [path]


def test_write_labels_error_on_replace_removes_tmp(tmp_path, monkeypatch):
    path = tmp_path / "labels.jsonl"
    write_labels(path, [record(1, 2)])
    before = path.read_bytes()

    def broken_replace(src, dst):
        raise OSError("rename failed")

    monkeypatch.setattr(label_mod.os, "replace", broken_replace)

    with pytest.raises(OSError, match="rename failed"):
        write_labels(path, [record(5, 6)])

    assert path.read_bytes() == before
    assert not (tmp_path / "labels.jsonl.tmp").exists()


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def as_json(rec):
    from dataclasses import asdict

    return json.dumps(asdict(rec))


def test_read_labels_skips_blank_lines(tmp_path):
    path = tmp_path / "labels.jsonl"
    write_lines(path, ["", as_json(record(1, 2)), "   ", as_json(record(3, 4)), ""])

    assert [r.key for r in read_labels(path)] == [(1, 2), (3, 4)]


def test_read_labels_bad_json_raises_value_error_with_line_number(tmp_path):
    path = tmp_path / "labels.jsonl"
    write_lines(path, [as_json(record(1, 2)), '{"a_id": 3, oops', as_json(record(5, 6))])

    with pytest.raises(ValueError, match=r"labels\.jsonl:2: bad record"):
        read_labels(path)


def test_read_labels_missing_required_field_raises_value_error(tmp_path):
    data = json.loads(as_json(record()))
    del data["topic"]
    path = tmp_path / "labels.jsonl"
    write_lines(path, [json.dumps(data)])

    with pytest.raises(ValueError, match=":1: bad record"):
        read_labels(path)


@pytest.mark.parametrize("line", ["[]", "null", "3"])
def test_read_labels_non_object_line_raises_value_error(tmp_path, line):
    path = tmp_path / "labels.jsonl"
    write_lines(path, [as_json(record()), line])

    with pytest.raises(ValueError, match=":2:"):
        read_labels(path)


def test_read_labels_ignores_unknown_fields(tmp_path):
    data = json.loads(as_json(record()))
    data["note"] = "added by hand"
    path = tmp_path / "labels.jsonl"
    write_lines(path, [json.dumps(data)])

    assert read_labels(path) == [record()]


@pytest.mark.parametrize("edit", ["delete", "blank", "null"])
def test_read_labels_missing_bucket_recomputed_from_distance(tmp_path, edit):
    data = json.loads(as_json(record(distance=0.4)))
    if edit == "delete":
        del data["bucket"]
    else:
        data["bucket"] = "" if edit == "blank" else None
    path = tmp_path / "labels.jsonl"
    write_lines(path, [json.dumps(data)])

    (rec,) = read_labels(path)

    assert rec.bucket == "far"


def test_read_labels_hand_edited_human_label_null_means_unreviewed(tmp_path):
    data = json.loads(as_json(record(human_label=True)))
    data["human_label"] = None
    path = tmp_path / "labels.jsonl"
    write_lines(path, [json.dumps(data)])

    assert read_labels(path)[0].human_label is None


# --- offline fake labeller -----------------------------------------------------


def test_echo_labels_overlapping_titles_are_same_story():
    rows = [
        {"id": 1, "source": "BBC", "title": "Nvidia unveils Blackwell chips", "text": "", "summary": "",
         "published_at": "2026-12-08T10:00:00+00:00"},
        {"id": 2, "source": "Verge", "title": "Nvidia unveils new Blackwell chips today", "text": "",
         "summary": "", "published_at": "2026-12-08T10:00:00+00:00"},
        {"id": 3, "source": "ESPN", "title": "Lakers beat Celtics", "text": "", "summary": "",
         "published_at": "2026-12-08T10:00:00+00:00"},
    ]
    prompt = build_pair_prompt([(0, rows[0], rows[1]), (5, rows[0], rows[2])])

    answer = echo_labels(prompt, PairLabels, PAIR_LABEL_SYSTEM)

    assert [(j.pair_id, j.same_story) for j in answer.labels] == [(0, True), (5, False)]
    assert all(j.confidence == "low" for j in answer.labels)


def test_fake_label_llm_labels_every_pair_offline(conn, articles):
    llm = fake_label_llm()

    labels, stats = label_pairs(conn, llm, chain_pairs(articles, 4), batch_size=3)

    assert set(labels) == {0, 1, 2, 3}
    assert stats["calls"] == 2
    assert {lab.model for lab in labels.values()} == {"fake-title-overlap"}
