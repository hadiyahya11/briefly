"""Tests for the ``python -m briefly.digest`` CLI: temp SQLite via --db, in-memory Qdrant, no real LLM."""
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from google import genai
from qdrant_client import models

from briefly import config, db
from briefly.cluster import Cluster
from briefly.digest import __main__ as cli
from briefly.digest.digest import Digest, DigestStory, fake_digest_llm
from briefly.index import store
from briefly.llm.client import FakeLLM, GeminiClient, LLMError
from briefly.sources import load_sources

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def vec(*components):
    v = np.zeros(config.DENSE_DIM, dtype=np.float32)
    v[: len(components)] = components
    return v


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is None else NOW.astimezone(tz)


def seed(db_path, client):
    """ai: one 2-source story plus a single; science: one article; sports: nothing."""
    conn = db.connect(db_path)
    db.init_db(conn)
    specs = [
        ("a", "ai", "BBC", "Chip export rules tightened", vec(1, 0)),
        ("b", "ai", "Guardian", "US tightens chip export rules", vec(0.99, 0.141)),
        ("c", "ai", "Verge", "New phone review", vec(0, 0, 1)),
        ("d", "science", "Nature", "Comet spotted", vec(0, 0, 0, 1)),
    ]
    ids = {}
    with conn:
        for name, topic, source, title, _ in specs:
            db.insert_article(conn, url=f"https://e.com/{name}", content_hash=name, topic=topic, source=source,
                              title=title, published_at=NOW - timedelta(hours=2), text=f"Text of {title}.")
            ids[name] = conn.execute("SELECT id FROM articles WHERE content_hash = ?", (name,)).fetchone()["id"]
    conn.close()
    store.ensure_collection(client)
    client.upsert(
        collection_name=config.COLLECTION,
        points=[models.PointStruct(id=ids[name], vector={store.DENSE_VECTOR: v.tolist()}, payload={})
                for name, *_, v in specs],
    )
    return ids


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Seeded temp DB, one in-memory Qdrant client, fixed now; spies on connect/close; no real LLM."""
    db_path = tmp_path / "cli.sqlite"
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "default.sqlite")  # never the real data/
    client = store.get_client(":memory:")
    ids = seed(db_path, client)

    events = []
    real_close = client.close

    def spy_close(*args, **kwargs):
        events.append("client.close")
        return real_close(*args, **kwargs)

    monkeypatch.setattr(client, "close", spy_close)

    def fake_get_client():
        events.append("get_client")
        return client

    monkeypatch.setattr(cli, "get_client", fake_get_client)

    conns = []
    real_connect = db.connect

    def spy_connect(path, *args, **kwargs):
        assert tmp_path in path.parents, f"CLI tried to open {path}"
        events.append(("db.connect", path))
        connection = real_connect(path, *args, **kwargs)
        conns.append(connection)
        return connection

    monkeypatch.setattr(cli.db, "connect", spy_connect)
    monkeypatch.setattr(cli, "datetime", FixedDatetime)

    def no_gemini(*args, **kwargs):
        raise AssertionError("tests must not build a real GeminiClient")

    monkeypatch.setattr(cli, "GeminiClient", no_gemini)
    monkeypatch.setattr(genai, "Client", no_gemini)

    yield SimpleNamespace(client=client, conns=conns, events=events, ids=ids, db_path=db_path, tmp_path=tmp_path)
    real_close()


def run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["briefly.digest", *args])
    return cli.main()


def digest_count(db_path):
    check = sqlite3.connect(db_path)  # not db.connect: the fixture patches it
    try:
        return check.execute("SELECT COUNT(*) FROM digests").fetchone()[0]
    finally:
        check.close()


def assert_closed(env):
    (connection,) = env.conns
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    assert env.events.count("client.close") == 1


# --- --fake ---------------------------------------------------------------------


def test_fake_run_prints_and_saves_every_topic(env, monkeypatch, capsys):
    run_main(monkeypatch, "--fake", "--db", str(env.db_path))

    out = capsys.readouterr().out
    assert "== AI & Tech: 2 stories · model fake-echo · saved as digest #" in out
    assert "== Science: 1 stories" in out
    empty = len(load_sources()) - 2  # only ai and science have clusters
    assert out.rstrip().endswith(f"topics: 2 ok · {empty} empty · 0 failed · LLM calls: 2")
    assert digest_count(env.db_path) == 2


def test_fake_run_lists_cited_sources(env, monkeypatch, capsys):
    run_main(monkeypatch, "--fake", "--topic", "ai", "--db", str(env.db_path))

    out = capsys.readouterr().out
    assert f"[{env.ids['a']}] BBC: Chip export rules tightened" in out
    assert f"[{env.ids['b']}] Guardian: US tightens chip export rules" in out
    assert "[2 src · 2 art]" in out
    assert "Agree:" in out


def test_topic_option_runs_one_topic(env, monkeypatch, capsys):
    run_main(monkeypatch, "--fake", "--topic", "science", "--db", str(env.db_path))

    out = capsys.readouterr().out
    assert "AI & Tech" not in out
    assert "topics: 1 ok · 0 empty · 0 failed · LLM calls: 1" in out


def test_stories_option_limits_stories(env, monkeypatch, capsys):
    run_main(monkeypatch, "--fake", "--topic", "ai", "--stories", "1", "--db", str(env.db_path))

    assert "== AI & Tech: 1 stories" in capsys.readouterr().out


def test_default_db_path_comes_from_config(env, monkeypatch):
    run_main(monkeypatch, "--fake", "--topic", "sports")

    assert ("db.connect", config.DB_PATH) in env.events


def test_without_fake_uses_gemini_client(env, monkeypatch, capsys):
    llm = fake_digest_llm()
    monkeypatch.setattr(cli, "GeminiClient", lambda: llm)

    run_main(monkeypatch, "--topic", "ai", "--db", str(env.db_path))

    assert llm.call_count == 1
    assert "LLM calls: 1" in capsys.readouterr().out


# --- --dry-run ------------------------------------------------------------------


def test_dry_run_prints_prompts_without_llm_or_saving(env, monkeypatch, capsys):
    def no_llm():
        raise AssertionError("--dry-run must not build an LLM client")

    monkeypatch.setattr(cli, "fake_digest_llm", no_llm)

    run_main(monkeypatch, "--dry-run", "--db", str(env.db_path))

    out = capsys.readouterr().out
    assert out.startswith("--- system instruction (")
    assert '<story n="1" sources="2"' in out
    assert "Topic: AI & Tech" in out
    assert "--- sports: no clusters in the window, no call would be made ---" in out
    assert "--- ai: prompt for 2 stories ---" in out
    assert "LLM calls" not in out
    assert digest_count(env.db_path) == 0


def test_dry_run_closes_conn_and_client(env, monkeypatch):
    run_main(monkeypatch, "--dry-run", "--db", str(env.db_path))

    assert_closed(env)


def test_dry_run_and_fake_are_mutually_exclusive(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--dry-run", "--fake", "--db", str(env.db_path))

    assert exc.value.code == 2


# --- argument errors -----------------------------------------------------------------


def test_missing_db_file_exits_2_and_creates_nothing(env, monkeypatch, capsys):
    missing = env.tmp_path / "typo" / "nope.sqlite"

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--db", str(missing))

    assert exc.value.code == 2
    assert not missing.exists()
    assert not missing.parent.exists()
    assert "no such file" in capsys.readouterr().err
    assert env.events == []


def test_db_pointing_to_directory_exits_2(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--db", str(env.tmp_path))

    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["0", "-1"])
def test_stories_below_one_exits_2(env, monkeypatch, value):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--stories", value, "--db", str(env.db_path))

    assert exc.value.code == 2
    assert env.events == []


def test_invalid_topic_exits_2(env, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--topic", "cooking", "--db", str(env.db_path))

    assert exc.value.code == 2


# --- failures and cleanup ----------------------------------------------------------------


def test_failed_topic_exits_1_after_printing_stats(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "fake_digest_llm", lambda: FakeLLM([LLMError("boom")]))

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--topic", "ai", "--db", str(env.db_path))

    assert exc.value.code == 1
    assert "topics: 0 ok · 0 empty · 1 failed · LLM calls: 1" in capsys.readouterr().out
    assert digest_count(env.db_path) == 0
    assert_closed(env)


def test_successful_run_closes_conn_and_client(env, monkeypatch):
    run_main(monkeypatch, "--fake", "--db", str(env.db_path))

    assert_closed(env)


def test_unexpected_error_still_closes_conn_and_client(env, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("bug")

    monkeypatch.setattr(cli, "run_digests", boom)

    with pytest.raises(ValueError, match="bug"):
        run_main(monkeypatch, "--fake", "--db", str(env.db_path))

    assert_closed(env)


def test_missing_api_key_exits_1_before_opening_anything(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "GeminiClient", GeminiClient)  # the real class; genai.Client stays blocked
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--db", str(env.db_path))

    assert exc.value.code == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err
    assert env.events == []


def test_qdrant_locked_exits_with_friendly_message(env, monkeypatch, capsys):
    def locked():
        raise RuntimeError("Storage folder data/qdrant_storage is already accessed by another instance")

    monkeypatch.setattr(cli, "get_client", locked)

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "--fake", "--db", str(env.db_path))

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Qdrant storage is in use by another process" in err
    assert "Traceback" not in err
    assert env.conns == []


def test_other_runtime_error_from_get_client_propagates(env, monkeypatch):
    def broken():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli, "get_client", broken)

    with pytest.raises(RuntimeError, match="disk on fire"):
        run_main(monkeypatch, "--fake", "--db", str(env.db_path))
    assert env.conns == []


# --- format_digest -------------------------------------------------------------------------


def test_format_digest_skips_cited_rows_not_found():
    story = DigestStory(
        rank=1, cluster=Cluster("ai", (1, 2), frozenset({"BBC"}), NOW), headline="H", summary="S",
        agreements=(), differences=("one differs",), cited_ids=(1, 2),
    )
    digest = Digest(topic="ai", created_at=NOW, model="m", stories=(story,))
    rows = [{"id": 1, "source": "BBC", "title": "Known"}]

    text = cli.format_digest(digest, "AI", rows)

    assert text.splitlines()[0] == "== AI: 1 stories · model m"
    assert "[1] BBC: Known" in text
    assert "[2]" not in text
    assert "Differ:" in text and "Agree:" not in text
