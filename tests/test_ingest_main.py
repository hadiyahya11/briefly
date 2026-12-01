import re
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
    a = {"entries": 10, "known": 3, "new": 6, "no_text": 1, "summary_only": 2}
    b = {"entries": 5, "skipped_old_or_invalid": 2, "new": 2, "duplicate": 1, "short_text": 1}
    stats = make_stats({("ai", "A"): a, ("science", "B"): b})

    expected = [a.get(key, 0) + b.get(key, 0) for key, _ in COLUMNS]
    assert total_values(format_report(stats)) == expected


def test_format_report_missing_keys_show_zero():
    stats = make_stats({("ai", "A"): {"new": 4}})

    row = body_rows(format_report(stats))[0]

    values = [int(v) for v in row.split()[2:]]
    assert values == [4 if key == "new" else 0 for key, _ in COLUMNS]


def test_format_report_shows_summary_only_count():
    stats = make_stats({("science", "Phys.org"): {"new": 3, "summary_only": 3}})

    header = format_report(stats).splitlines()[0].split()
    row = body_rows(format_report(stats))[0].split()

    assert row[header.index("summary")] == "3"


def test_format_report_has_one_column_per_stat():
    header = format_report(make_stats({})).splitlines()[0]

    assert header.split() == ["topic", "source"] + [title for _, title in COLUMNS]


def test_format_report_empty_stats_gives_header_and_zero_total():
    report = format_report(make_stats({}))

    assert body_rows(report) == []
    assert total_values(report) == [0] * len(COLUMNS)


def column_ends(line: str) -> list[int]:
    """End index of each whitespace-separated token in the line."""
    return [m.end() for m in re.finditer(r"\S+", line)]


LONG_SOURCE = "The Extremely Long Name Of A News Outlet"  # 40 chars, wider than the old 24


def test_format_report_long_source_keeps_every_line_the_same_length():
    stats = make_stats({
        ("ai", LONG_SOURCE): {"entries": 12, "new": 3},
        ("ai", "BBC"): {"entries": 5, "known": 5},
    })

    lines = format_report(stats).splitlines()

    assert len({len(line) for line in lines}) == 1


def test_format_report_long_source_is_not_truncated():
    stats = make_stats({("ai", LONG_SOURCE): {"entries": 1}, ("ai", "BBC"): {"entries": 1}})

    assert any(LONG_SOURCE in row for row in body_rows(format_report(stats)))


def test_format_report_long_source_numeric_columns_line_up():
    """The last len(COLUMNS) tokens of the header, every row and TOTAL end at the same positions."""
    stats = make_stats({
        ("ai", LONG_SOURCE): {"entries": 120, "skipped_old_or_invalid": 7, "new": 3},
        ("ai", "BBC"): {"entries": 5, "known": 5},
        ("science", "Nature"): {"entries": 1, "short_text": 1},
    })

    lines = format_report(stats).splitlines()
    table = [lines[0], *body_rows("\n".join(lines)), lines[-1]]

    ends = {tuple(column_ends(line)[-len(COLUMNS):]) for line in table}
    assert len(ends) == 1


def test_format_report_long_topic_keeps_every_line_the_same_length():
    stats = make_stats({("a_very_long_topic_key", "A"): {"new": 1}, ("ai", "B"): {"new": 2}})

    lines = format_report(stats).splitlines()

    assert len({len(line) for line in lines}) == 1


def test_format_report_empty_stats_lines_have_the_same_length():
    lines = format_report(make_stats({})).splitlines()

    assert len(lines) == 4  # header, separator, separator, TOTAL
    assert len({len(line) for line in lines}) == 1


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
