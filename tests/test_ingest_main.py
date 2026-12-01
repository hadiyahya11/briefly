from collections import Counter, defaultdict

import pytest

from briefly import db
from briefly.ingest import __main__ as cli
from briefly.ingest.__main__ import COLUMNS, format_report
from briefly.sources import Feed, Topic


def make_stats(data: dict) -> defaultdict:
    stats = defaultdict(Counter)
    for key, counts in data.items():
        stats[key] = Counter(counts)
    return stats


def body_rows(report: str) -> list[str]:
    """Data rows only: drop the header, the two separator lines and TOTAL."""
    lines = report.splitlines()
    return lines[2:-2]


def total_values(report: str) -> list[int]:
    total = report.splitlines()[-1]
    assert total.startswith("TOTAL")
    return [int(v) for v in total.split()[1:]]


# ---------------------------------------------------------------- format_report

def test_format_report_rows_are_sorted_by_topic_then_source():
    stats = make_stats({
        ("sports", "Z"): {"entries": 1},
        ("ai", "B"): {"entries": 1},
        ("ai", "A"): {"entries": 1},
    })

    rows = body_rows(format_report(stats))

    assert [row.split()[:2] for row in rows] == [["ai", "A"], ["ai", "B"], ["sports", "Z"]]


def test_format_report_total_sums_each_column():
    stats = make_stats({
        ("ai", "A"): {"entries": 10, "known": 3, "new": 6, "no_text": 1},
        ("science", "B"): {"entries": 5, "skipped_old_or_invalid": 2, "new": 2, "duplicate": 1, "short_text": 1},
    })

    assert total_values(format_report(stats)) == [15, 2, 3, 8, 1, 1, 1]


def test_format_report_missing_keys_show_zero():
    stats = make_stats({("ai", "A"): {"new": 4}})

    row = body_rows(format_report(stats))[0]

    values = [int(v) for v in row.split()[2:]]
    assert values == [0, 0, 0, 4, 0, 0, 0]


def test_format_report_has_one_column_per_stat():
    header = format_report(make_stats({})).splitlines()[0]

    assert header.split() == ["topic", "source"] + [title for _, title in COLUMNS]


def test_format_report_empty_stats_gives_header_and_zero_total():
    report = format_report(make_stats({}))

    assert body_rows(report) == []
    assert total_values(report) == [0] * len(COLUMNS)


# ---------------------------------------------------------------- main

TOPICS = [
    Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),)),
    Topic(key="science", label="Science", feeds=(Feed("B", "https://b.example.com/rss"),)),
]


@pytest.fixture
def fake_cli(monkeypatch, tmp_path):
    """Patch main()'s dependencies; returns the list of topic lists passed to ingest_all."""
    calls = []

    def fake_ingest_all(conn, topics=None):
        calls.append(topics)
        return make_stats({(t.key, f.name): {"entries": 1} for t in topics for f in t.feeds})

    real_connect = db.connect
    monkeypatch.setattr(cli, "ingest_all", fake_ingest_all)
    monkeypatch.setattr(cli, "load_sources", lambda: TOPICS)
    monkeypatch.setattr(cli.db, "connect", lambda: real_connect(tmp_path / "cli.sqlite"))
    return calls


def test_main_without_topic_ingests_all_topics(fake_cli, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["briefly.ingest"])

    cli.main()

    assert fake_cli == [TOPICS]
    assert "TOTAL" in capsys.readouterr().out


def test_main_topic_flag_filters_topics(fake_cli, monkeypatch):
    monkeypatch.setattr("sys.argv", ["briefly.ingest", "--topic", "science"])

    cli.main()

    assert fake_cli == [[TOPICS[1]]]


def test_main_invalid_topic_exits(fake_cli, monkeypatch):
    monkeypatch.setattr("sys.argv", ["briefly.ingest", "--topic", "cooking"])

    with pytest.raises(SystemExit):
        cli.main()

    assert fake_cli == []
