"""Tests for ``python -m briefly.eval``: tmp SQLite, in-memory Qdrant, fake labeller, fixed now.

Every test runs under ``guard_defaults``: the default paths (data/eval/labels.jsonl,
labels-fake.jsonl, data/briefly.sqlite) are redirected into tmp_path and checked to
stay unused, and the Gemini client is replaced by one that fails the test.
"""
import json
import logging
import sqlite3
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pytest

from briefly import config, db
from briefly.eval import __main__ as cli
from briefly.eval.label import read_labels, write_labels
from briefly.index import store
from briefly.llm.client import FakeLLM, LLMError
from briefly.sources import load_sources
from eval_helpers import NOW, add_article, at_angle, upsert

ORIGINAL_FAKE_LABELS_FILE = cli.FAKE_LABELS_FILE
ORIGINAL_LABELS_FILE = config.EVAL_LABELS_FILE
ORIGINAL_EVAL_DIR = config.EVAL_DIR


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is None else NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def guard_defaults(tmp_path, monkeypatch):
    """Point every default path into tmp_path; fail if a test wrote to one it didn't opt into."""
    defaults = tmp_path / "defaults"
    guard = SimpleNamespace(
        labels=defaults / "labels.jsonl",
        fake=defaults / "labels-fake.jsonl",
        db=defaults / "briefly.sqlite",
        allow_fake=False,
    )
    monkeypatch.setattr(config, "EVAL_LABELS_FILE", guard.labels)
    monkeypatch.setattr(config, "DB_PATH", guard.db)
    monkeypatch.setattr(cli, "FAKE_LABELS_FILE", guard.fake)

    def no_gemini(*args, **kwargs):
        raise AssertionError("tests must not build a GeminiClient")

    monkeypatch.setattr(cli, "GeminiClient", no_gemini)
    yield guard
    assert not guard.labels.exists(), "the default labels.jsonl path was used"
    assert not guard.db.exists(), "the default database path was used"
    if not guard.allow_fake:
        assert not guard.fake.exists(), "the default labels-fake.jsonl path was used"


# 6 ai articles: two near-duplicate stories (titles overlap -> fake label "same") and others.
SPECS = [
    (0, "Nvidia unveils Blackwell chips for data centers", 0),
    (1, "Nvidia unveils Blackwell chips, data centers rejoice", 10),
    (2, "OpenAI releases a new reasoning model", 40),
    (3, "OpenAI reasoning model released to developers", 50),
    (4, "Apple settles a patent lawsuit", 100),
    (5, "Quantum computer breaks a record", 150),
]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Seeded tmp DB + in-memory Qdrant patched into the CLI; spies on closes."""
    db_path = tmp_path / "eval.sqlite"
    seed_conn = db.connect(db_path)
    db.init_db(seed_conn)
    ids = [add_article(seed_conn, n, hours_ago=1 + n, title=title, text=f"{title}. More text.")
           for n, title, _ in SPECS]
    seed_conn.close()

    client = store.get_client(":memory:")
    upsert(client, {i: at_angle(angle) for i, (_, _, angle) in zip(ids, SPECS)})

    events = []
    real_close = client.close

    def spy_close(*args, **kwargs):
        # record only: the same in-memory client serves several commands; closed for real at teardown
        events.append("client.close")

    monkeypatch.setattr(client, "close", spy_close)

    def fake_get_client():
        events.append("get_client")
        return client

    monkeypatch.setattr(cli, "get_client", fake_get_client)

    conns = []
    real_connect = db.connect

    def spy_connect(path, *args, **kwargs):
        events.append(("db.connect", path))
        connection = real_connect(path, *args, **kwargs)
        conns.append(connection)
        return connection

    monkeypatch.setattr(cli.db, "connect", spy_connect)
    monkeypatch.setattr(cli, "datetime", FixedDatetime)

    yield SimpleNamespace(db_path=db_path, client=client, ids=ids, events=events, conns=conns,
                          labels=tmp_path / "out" / "labels.jsonl")
    real_close()


def run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["briefly.eval", *map(str, args)])
    return cli.main()


def sample_label(env, monkeypatch, *extra):
    return run_main(monkeypatch, "--db", env.db_path, "--labels", env.labels, "sample-label", "--fake", *extra)


def is_closed(conn):
    try:
        conn.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


# --- sample-label --------------------------------------------------------------


def test_sample_label_fake_writes_every_pair_to_given_path(env, monkeypatch, capsys):
    sample_label(env, monkeypatch)

    records = read_labels(env.labels)
    assert len(records) == 15  # 6 articles -> 15 pairs, fewer than the config quotas
    assert {r.topic for r in records} == {"ai"}
    assert all(r.llm_model == "fake-title-overlap" for r in records)
    assert all(r.window_end == "2026-12-08T12:00:00+00:00" and r.window_size == 6 for r in records)
    by_key = {r.key: r.llm_label for r in records}
    assert by_key[(env.ids[0], env.ids[1])] is True  # overlapping titles
    assert by_key[(env.ids[0], env.ids[5])] is False
    out = capsys.readouterr().out
    windows = ", ".join(f"{t.key}={6 if t.key == 'ai' else 0}" for t in load_sources())
    assert f"sampled 15 pairs from windows {windows} articles" in out
    assert f"wrote 15 pairs to {env.labels}" in out
    assert "failed batches 0 · LLM requests 1" in out
    assert "borderline" in out and "far" in out  # bucket distribution table


def test_sample_label_uses_given_db(env, monkeypatch):
    sample_label(env, monkeypatch)

    assert ("db.connect", env.db_path) in env.events


def test_sample_label_batch_size_and_window_hours_pass_through(env, monkeypatch, capsys):
    sample_label(env, monkeypatch, "--batch-size", "4", "--window-hours", "12")

    records = read_labels(env.labels)
    assert {r.window_hours for r in records} == {12.0}
    assert {r.window_size for r in records} == {6}  # all 6 articles are within 12 h
    assert "LLM requests 4" in capsys.readouterr().out  # ceil(15 / 4)


def test_sample_label_seed_passes_through(env, monkeypatch):
    seen = []
    real = cli.sample_pairs

    def spy(*args, **kwargs):
        seen.append(kwargs["seed"])
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "sample_pairs", spy)

    sample_label(env, monkeypatch, "--seed", "123")

    assert seen == [123]


def test_sample_label_same_seed_same_file(env, monkeypatch):
    sample_label(env, monkeypatch, "--seed", "5")
    first = env.labels.read_bytes()

    sample_label(env, monkeypatch, "--seed", "5", "--force")

    assert env.labels.read_bytes() == first


def test_sample_label_refuses_to_overwrite_without_force(env, monkeypatch, capsys):
    env.labels.parent.mkdir(parents=True)
    env.labels.write_text("precious\n")

    with pytest.raises(SystemExit) as exc:
        sample_label(env, monkeypatch)

    assert exc.value.code == 1
    assert "already exists" in capsys.readouterr().err
    assert env.labels.read_text() == "precious\n"
    assert "get_client" not in env.events
    assert not env.labels.with_name("labels.jsonl.bak").exists()


def test_sample_label_force_backs_up_and_warns_about_human_labels(env, monkeypatch, capsys, caplog):
    sample_label(env, monkeypatch)
    records = read_labels(env.labels)
    records[0] = replace(records[0], human_label=True)
    records[1] = replace(records[1], human_label=False)
    write_labels(env.labels, records)
    before = env.labels.read_bytes()
    capsys.readouterr()

    with caplog.at_level(logging.WARNING, logger="briefly.eval"):
        sample_label(env, monkeypatch, "--force")

    backup = env.labels.with_name("labels.jsonl.bak")
    assert backup.read_bytes() == before
    assert "holds 2 human labels" in caplog.text
    assert f"backed up {env.labels} to {backup}" in capsys.readouterr().out
    assert all(r.human_label is None for r in read_labels(env.labels))


def test_sample_label_force_without_human_labels_backs_up_silently(env, monkeypatch, caplog):
    sample_label(env, monkeypatch)

    with caplog.at_level(logging.WARNING, logger="briefly.eval"):
        sample_label(env, monkeypatch, "--force")

    assert env.labels.with_name("labels.jsonl.bak").is_file()
    assert "human labels" not in caplog.text


def test_sample_label_force_over_unreadable_file_still_backs_up(env, monkeypatch):
    env.labels.parent.mkdir(parents=True)
    env.labels.write_text("not json\n")

    sample_label(env, monkeypatch, "--force")

    assert env.labels.with_name("labels.jsonl.bak").read_text() == "not json\n"
    assert len(read_labels(env.labels)) == 15


def test_default_fake_path_is_labels_fake_not_labels():
    assert ORIGINAL_FAKE_LABELS_FILE.name == "labels-fake.jsonl"
    assert ORIGINAL_FAKE_LABELS_FILE.parent == ORIGINAL_EVAL_DIR
    assert ORIGINAL_FAKE_LABELS_FILE != ORIGINAL_LABELS_FILE


def test_sample_label_fake_without_labels_writes_the_fake_default(env, monkeypatch, guard_defaults):
    guard_defaults.allow_fake = True

    run_main(monkeypatch, "--db", env.db_path, "sample-label", "--fake")

    assert guard_defaults.fake.is_file()
    assert not guard_defaults.labels.exists()


def test_sample_label_missing_api_key_exits_before_opening_anything(env, monkeypatch, capsys):
    def no_key():
        raise LLMError("GEMINI_API_KEY is not set")

    monkeypatch.setattr(cli, "GeminiClient", no_key)

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", env.db_path, "--labels", env.labels, "sample-label")

    assert exc.value.code == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err
    assert env.events == []
    assert not env.labels.exists()


def test_sample_label_failed_batch_writes_file_and_exits_1(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "fake_label_llm", lambda: FakeLLM([LLMError("boom")] * 10))

    with pytest.raises(SystemExit) as exc:
        sample_label(env, monkeypatch, "--batch-size", "10")

    assert exc.value.code == 1
    records = read_labels(env.labels)
    assert len(records) == 15
    assert all(r.llm_label is None for r in records)
    assert "failed batches 2" in capsys.readouterr().out


def test_sample_label_empty_windows_exits_and_closes(env, monkeypatch, capsys, tmp_path):
    empty = tmp_path / "empty.sqlite"
    conn = db.connect(empty)
    db.init_db(conn)
    conn.close()

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", empty, "--labels", env.labels, "sample-label", "--fake")

    assert exc.value.code == 1
    assert "no pairs to sample" in capsys.readouterr().err
    assert not env.labels.exists()
    assert "client.close" in env.events
    assert all(is_closed(c) for c in env.conns)


def test_sample_label_closes_conn_and_client(env, monkeypatch):
    sample_label(env, monkeypatch)

    assert env.events.count("client.close") == 1
    assert env.conns and all(is_closed(c) for c in env.conns)


def test_sample_label_closes_when_labelling_raises(env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(cli, "label_pairs", boom)

    with pytest.raises(RuntimeError, match="bug"):
        sample_label(env, monkeypatch)

    assert "client.close" in env.events
    assert all(is_closed(c) for c in env.conns)


def test_sample_label_does_not_write_to_sqlite(env, monkeypatch):
    def dump():
        check = sqlite3.connect(env.db_path)
        try:
            return [tuple(r) for r in check.execute("SELECT * FROM articles ORDER BY id")]
        finally:
            check.close()

    before = dump()
    sample_label(env, monkeypatch)

    assert dump() == before


def locked():
    raise RuntimeError("Storage folder data/qdrant_storage is already accessed by another instance of Qdrant client.")


def test_sample_label_qdrant_locked_friendly_message(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_client", locked)

    with pytest.raises(SystemExit) as exc:
        sample_label(env, monkeypatch)

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "in use by another process" in err
    assert "Traceback" not in err
    assert env.conns == []


def test_sample_label_other_qdrant_error_propagates(env, monkeypatch):
    def broken():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli, "get_client", broken)

    with pytest.raises(RuntimeError, match="disk on fire"):
        sample_label(env, monkeypatch)


# --- report ----------------------------------------------------------------------


@pytest.fixture
def labelled(env, monkeypatch, capsys):
    sample_label(env, monkeypatch)
    capsys.readouterr()
    env.events.clear()
    env.conns.clear()
    return env


def report(env, monkeypatch, *extra):
    return run_main(monkeypatch, "--db", env.db_path, "--labels", env.labels, "report", *extra)


def test_report_prints_summary_table_and_best_thresholds(labelled, monkeypatch, capsys):
    report(labelled, monkeypatch)

    out = capsys.readouterr().out
    assert f"labels: {labelled.labels} · 15 pairs · gold from human 0, LLM 15, unlabelled 0" in out
    assert "labeller fake-title-overlap (15)" in out
    assert "no pairs reviewed yet" in out
    assert "threshold" in out and "F0.5" in out
    table = [line for line in out.splitlines() if line.strip()[:4] in {f"0.{k}" for k in range(10, 36)}]
    assert len(table) == 26
    assert "best F1: threshold" in out
    assert "best F0.5: threshold" in out
    assert f"current CLUSTER_DISTANCE_THRESHOLD = {config.CLUSTER_DISTANCE_THRESHOLD}" in out
    assert "could not be scored" not in out


def test_report_markdown_table(labelled, monkeypatch, capsys):
    report(labelled, monkeypatch, "--markdown")

    out = capsys.readouterr().out
    assert "| threshold | P | R | F1 | F0.5 | TP | FP | FN | pos | neg | note |" in out
    assert sum(line.startswith("| ") for line in out.splitlines()) == 1 + 26


def test_report_agreement_line_with_human_labels(labelled, monkeypatch, capsys):
    records = read_labels(labelled.labels)
    records[0] = replace(records[0], human_label=records[0].llm_label)
    records[1] = replace(records[1], human_label=not records[1].llm_label)
    write_labels(labelled.labels, records)

    report(labelled, monkeypatch)

    out = capsys.readouterr().out
    assert "LLM-human agreement: 1/2 (50%)" in out
    assert "gold from human 2, LLM 13" in out


def test_report_no_labelled_pairs_says_undefined(labelled, monkeypatch, capsys):
    records = [replace(r, llm_label=None, confidence=None, reason=None) for r in read_labels(labelled.labels)]
    write_labels(labelled.labels, records)

    report(labelled, monkeypatch)

    out = capsys.readouterr().out
    assert "best F1: undefined (no positive pairs)" in out
    assert "best F0.5: undefined (no positive pairs)" in out


def test_report_no_positive_pairs_says_undefined(labelled, monkeypatch, capsys):
    records = [replace(r, llm_label=False) for r in read_labels(labelled.labels)]
    write_labels(labelled.labels, records)

    report(labelled, monkeypatch)

    out = capsys.readouterr().out
    assert "best F0.5: undefined (no positive pairs)" in out


def test_report_positives_never_merged_says_no_threshold_merges(labelled, monkeypatch, capsys):
    """The only same-story pair is 150 degrees apart: no swept threshold (<= 0.35) merges it."""
    far = (labelled.ids[0], labelled.ids[5])
    records = [replace(r, llm_label=r.key == far) for r in read_labels(labelled.labels)]
    write_labels(labelled.labels, records)

    report(labelled, monkeypatch)

    out = capsys.readouterr().out
    assert "best F1: undefined (no threshold merges a same-story pair)" in out
    assert "best F0.5: undefined (no threshold merges a same-story pair)" in out
    assert "no positive pairs" not in out


def test_report_warns_when_window_size_changed(labelled, monkeypatch, caplog):
    records = [replace(r, window_size=7) for r in read_labels(labelled.labels)]
    write_labels(labelled.labels, records)

    with caplog.at_level(logging.WARNING, logger="briefly.eval"):
        report(labelled, monkeypatch)

    assert "6 articles now, 7 when sampled" in caplog.text


def test_report_rebuilds_each_window_once(labelled, monkeypatch):
    calls = []
    real = cli.load_window

    def spy(*args, **kwargs):
        calls.append(kwargs["end"])
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "load_window", spy)

    report(labelled, monkeypatch)

    assert calls == [NOW]


def test_report_warns_about_skipped_pairs(labelled, monkeypatch, capsys):
    records = read_labels(labelled.labels)
    records[0] = replace(records[0], a_id=9999)
    write_labels(labelled.labels, records)

    report(labelled, monkeypatch)

    assert "warning: 1 labelled pairs could not be scored" in capsys.readouterr().out


def test_report_closes_conn_and_client(labelled, monkeypatch):
    report(labelled, monkeypatch)

    assert labelled.events.count("client.close") == 1
    assert labelled.conns and all(is_closed(c) for c in labelled.conns)


def test_report_qdrant_locked_friendly_message(labelled, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_client", locked)

    with pytest.raises(SystemExit) as exc:
        report(labelled, monkeypatch)

    assert exc.value.code == 1
    assert "in use by another process" in capsys.readouterr().err
    assert labelled.conns == []


def test_report_missing_labels_file_exits(env, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        report(env, monkeypatch)

    assert exc.value.code == 1
    assert "no such file" in capsys.readouterr().err
    assert env.events == []


def test_report_does_not_modify_labels_file(labelled, monkeypatch):
    before = labelled.labels.read_bytes()

    report(labelled, monkeypatch)

    assert labelled.labels.read_bytes() == before


# --- review -----------------------------------------------------------------------


def review(env, monkeypatch, stdin, *extra):
    """Run ``review`` with scripted answers through a patched ``builtins.input`` (EOF when they run out)."""
    answers = stdin.splitlines()

    def fake_input(prompt=""):
        if not answers:
            raise EOFError
        return answers.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)
    return run_main(monkeypatch, "--db", env.db_path, "--labels", env.labels, "review", *extra)


def test_review_records_answers_in_labels_file(labelled, monkeypatch, capsys):
    review(labelled, monkeypatch, "y\nn\nq\n")

    reviewed = [r for r in read_labels(labelled.labels) if r.human_label is not None]
    assert len(reviewed) == 2
    assert sum(r.human_label == r.llm_label for r in reviewed) == 1
    out = capsys.readouterr().out
    assert "0 pairs reviewed so far; 15 to go in this session" in out  # --n defaults to 20 > 15 pairs
    assert "This session: 1 agreed, 1 disagreed, 0 skipped" in out


def test_review_n_limits_the_plan(labelled, monkeypatch, capsys):
    review(labelled, monkeypatch, "", "--n", "3")

    assert "0 pairs reviewed so far; 3 to go in this session" in capsys.readouterr().out


def test_review_eof_quits_cleanly(labelled, monkeypatch, capsys):
    before = labelled.labels.read_bytes()

    review(labelled, monkeypatch, "")

    assert labelled.labels.read_bytes() == before
    assert "This session: 0 agreed" in capsys.readouterr().out


def test_review_resumes_across_sessions(labelled, monkeypatch, capsys):
    review(labelled, monkeypatch, "y\nq\n", "--n", "3")
    review(labelled, monkeypatch, "n\nn\n", "--n", "3")

    out = capsys.readouterr().out
    assert "1 pairs reviewed so far; 2 to go" in out
    assert sum(r.human_label is not None for r in read_labels(labelled.labels)) == 3


def test_review_closes_conn_and_does_not_open_qdrant(labelled, monkeypatch):
    review(labelled, monkeypatch, "q\n")

    assert "get_client" not in labelled.events
    assert labelled.conns and all(is_closed(c) for c in labelled.conns)


def test_review_missing_labels_file_exits(env, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        review(env, monkeypatch, "y\n")

    assert exc.value.code == 1
    assert "sample-label` first" in capsys.readouterr().err


# --- argument checks ----------------------------------------------------------------


@pytest.mark.parametrize(
    "args, message",
    [
        (["sample-label", "--fake", "--batch-size", "0"], "--batch-size must be at least 1"),
        (["review", "--n", "0"], "--n must be at least 1"),
    ],
)
def test_invalid_numbers_rejected(env, monkeypatch, capsys, args, message):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", env.db_path, "--labels", env.labels, *args)

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert env.events == []


def test_missing_db_rejected(env, monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", tmp_path / "nope.sqlite", "--labels", env.labels, "report")

    assert exc.value.code == 2
    assert "no such file" in capsys.readouterr().err
    assert not (tmp_path / "nope.sqlite").exists()


def test_command_required(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", env.db_path)

    assert exc.value.code == 2


def test_labels_file_is_json_lines(labelled):
    lines = labelled.labels.read_text(encoding="utf-8").splitlines()

    assert all(isinstance(json.loads(line), dict) for line in lines)
