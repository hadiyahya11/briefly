import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import feedparser
import httpx
import pytest

from briefly import db
from briefly.ingest import fetch
from briefly.ingest.fetch import (
    Candidate,
    clean_html,
    collect_candidates,
    content_hash,
    create_candidate,
    download_and_store,
    extract_text,
    fetch_feed,
    ingest_all,
    normalize_url,
    store_article,
)
from briefly.sources import Feed, Topic

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------- helpers

def rss(*items: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<rss version="2.0"><channel><title>Test feed</title><link>https://example.com/</link>'
        "<description>d</description>" + "".join(items) + "</channel></rss>"
    )


def item(title=None, link=None, pub_date=None, description=None) -> str:
    parts = ["<item>"]
    if title is not None:
        parts.append(f"<title>{title}</title>")
    if link is not None:
        parts.append(f"<link>{link}</link>")
    if pub_date is not None:
        parts.append(f"<pubDate>{pub_date}</pubDate>")
    if description is not None:
        parts.append(f"<description><![CDATA[{description}]]></description>")
    parts.append("</item>")
    return "".join(parts)


def rfc822(dt: datetime) -> str:
    return format_datetime(dt, usegmt=True)


def one_entry(**kwargs):
    entries = feedparser.parse(rss(item(**kwargs))).entries
    assert len(entries) == 1
    return entries[0]


def recent() -> str:
    """A pubDate one hour before the real clock (collect_candidates uses the real now)."""
    return rfc822(datetime.now(timezone.utc) - timedelta(hours=1))


def make_candidate(n: int, **overrides) -> Candidate:
    fields = dict(
        topic="ai",
        source="Outlet",
        url=f"https://example.com/article-{n}",
        title=f"Story number {n}",
        summary=f"Summary of story {n}",
        published_at=NOW,
    )
    fields.update(overrides)
    return Candidate(**fields)


def html_response(body: bytes, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=body, headers={"content-type": "text/html; charset=utf-8"})


# ---------------------------------------------------------------- normalize_url

@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/a?utm_source=x&utm_medium=rss", "https://example.com/a"),
        ("https://example.com/a?UTM_Source=x&id=3", "https://example.com/a?id=3"),
        ("https://bbc.co.uk/news/1?at_medium=RSS&at_campaign=rss", "https://bbc.co.uk/news/1"),
        ("https://example.com/a?fbclid=abc&gclid=def", "https://example.com/a"),
        ("https://example.com/a?ref=hn&ref_src=twsrc&cmpid=1&ocid=2", "https://example.com/a"),
        ("https://example.com/a?FBCLID=abc", "https://example.com/a"),
    ],
)
def test_normalize_url_drops_tracking_params(url, expected):
    assert normalize_url(url) == expected


def test_normalize_url_keeps_other_params_in_order():
    assert normalize_url("https://example.com/a?z=1&utm_source=x&a=2&m=3") == "https://example.com/a?z=1&a=2&m=3"


def test_normalize_url_drops_fragment():
    assert normalize_url("https://example.com/a?id=1#comments") == "https://example.com/a?id=1"


def test_normalize_url_lowercases_scheme_and_host_but_not_path():
    assert normalize_url("HTTPS://News.Example.COM/Path/To/Article") == "https://news.example.com/Path/To/Article"


def test_normalize_url_strips_trailing_slash():
    assert normalize_url("https://example.com/a/b/") == "https://example.com/a/b"


@pytest.mark.parametrize("url", ["https://example.com", "https://example.com/", "https://example.com/?utm_source=x"])
def test_normalize_url_bare_domain_keeps_root_slash(url):
    assert normalize_url(url) == "https://example.com/"


def test_normalize_url_keeps_blank_value_params():
    assert normalize_url("https://example.com/a?page=&id=3") == "https://example.com/a?page=&id=3"


def test_normalize_url_strips_surrounding_whitespace():
    assert normalize_url("  https://example.com/a \n") == "https://example.com/a"


def test_normalize_url_is_idempotent():
    once = normalize_url("HTTPS://Example.com/A/?b=2&utm_source=x&a=1#frag")

    assert normalize_url(once) == once


# ---------------------------------------------------------------- content_hash

def test_content_hash_returns_64_hex_chars():
    assert re.fullmatch(r"[0-9a-f]{64}", content_hash("Title", "Text"))


def test_content_hash_ignores_case_and_whitespace():
    assert content_hash("Big  News\n", "Some   TEXT\there") == content_hash("big news", "some text here")


def test_content_hash_only_counts_text_prefix():
    prefix = "x" * fetch.HASH_PREFIX_LEN

    assert content_hash("T", prefix + " footer A") == content_hash("T", prefix + " footer B")


def test_content_hash_changes_within_text_prefix():
    assert content_hash("T", "body one") != content_hash("T", "body two")


def test_content_hash_changes_with_title():
    assert content_hash("Title one", "same text") != content_hash("Title two", "same text")


def test_content_hash_separates_title_from_text():
    """Moving a word between title and text must not give the same hash."""
    assert content_hash("a b", "c") != content_hash("a", "b c")


# ---------------------------------------------------------------- clean_html

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<p>Hello <b>world</b></p>", "Hello world"),
        ("Fish &amp; chips &lt;3 &quot;yum&quot; &#39;ok&#39;", 'Fish & chips <3 "yum" \'ok\''),
        ("  lots\n\nof \t  space  ", "lots of space"),
        ("<p>one</p><p>two</p>", "one two"),
        ('<img src="x.png" alt="pic"/>Caption<br/>line', "Caption line"),
        ("", ""),
    ],
)
def test_clean_html(raw, expected):
    assert clean_html(raw) == expected


# ---------------------------------------------------------------- create_candidate

def test_create_candidate_builds_candidate_from_entry():
    entry = one_entry(
        title="  Big   story ",
        link="https://Example.com/story/?utm_source=rss",
        pub_date=rfc822(NOW - timedelta(hours=2)),
        description="<p>The <b>summary</b> &amp; more</p>",
    )

    candidate = create_candidate(entry, topic="ai", source="Outlet", now=NOW)

    assert candidate == Candidate(
        topic="ai",
        source="Outlet",
        url="https://example.com/story",
        title="Big story",
        summary="The summary & more",
        published_at=NOW - timedelta(hours=2),
    )


def test_create_candidate_published_at_is_utc():
    entry = one_entry(title="T", link="https://e.com/a", pub_date="Mon, 30 Nov 2026 13:00:00 +0200")

    candidate = create_candidate(entry, "ai", "Outlet", now=NOW)

    assert candidate.published_at == datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc)
    assert candidate.published_at.utcoffset() == timedelta(0)


def test_create_candidate_skips_entry_without_link():
    entry = one_entry(title="T", pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW) is None


@pytest.mark.parametrize("title", [None, "", "   "])
def test_create_candidate_skips_entry_without_title(title):
    entry = one_entry(title=title, link="https://e.com/a", pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW) is None


def test_create_candidate_skips_entry_older_than_max_age():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW - fetch.MAX_ENTRY_AGE - timedelta(minutes=1)))

    assert create_candidate(entry, "ai", "Outlet", now=NOW) is None


def test_create_candidate_keeps_entry_exactly_at_max_age():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW - fetch.MAX_ENTRY_AGE))

    assert create_candidate(entry, "ai", "Outlet", now=NOW) is not None


def test_create_candidate_missing_date_falls_back_to_now():
    entry = one_entry(title="T", link="https://e.com/a")

    assert create_candidate(entry, "ai", "Outlet", now=NOW).published_at == NOW


def test_create_candidate_clamps_future_date_to_now():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW + timedelta(days=2)))

    assert create_candidate(entry, "ai", "Outlet", now=NOW).published_at == NOW


def test_create_candidate_uses_updated_date_when_published_missing():
    atom = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom"><title>t</title><id>urn:f</id>'
        "<updated>2026-11-30T09:00:00Z</updated>"
        '<entry><title>Atom story</title><link href="https://e.com/atom"/><id>urn:1</id>'
        "<updated>2026-11-30T09:00:00Z</updated></entry></feed>"
    )
    entry = feedparser.parse(atom).entries[0]
    assert not entry.get("published_parsed")

    candidate = create_candidate(entry, "ai", "Outlet", now=NOW)

    assert candidate.published_at == datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)


def test_create_candidate_missing_summary_gives_empty_string():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW).summary == ""


def test_create_candidate_full_text_defaults_to_true():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW).full_text is True


def test_create_candidate_passes_full_text_false_through():
    entry = one_entry(title="T", link="https://e.com/a", pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW, full_text=False).full_text is False


@pytest.mark.parametrize(
    "link",
    [
        "https://www.bbc.co.uk/sport/football/videos/abc123",
        "https://www.theguardian.com/football/video/2026/nov/30/highlights",
        "https://example.com/VIDEO/clip",
        "https://example.com/news/Videos/",
        "https://example.com/video",
        "https://example.com/a/video?id=3",
    ],
)
def test_create_candidate_skips_video_pages(link):
    entry = one_entry(title="Highlights", link=link, pub_date=rfc822(NOW))

    assert create_candidate(entry, "sports", "Outlet", now=NOW) is None


@pytest.mark.parametrize(
    "link",
    [
        "https://example.com/videogames/review",
        "https://example.com/news/video-game-review",
        "https://example.com/news/videos2026/x",
        "https://example.com/news/myvideo",
        "https://example.com/news/story?format=video",
        "https://video.example.com/news/story",
    ],
)
def test_create_candidate_keeps_urls_that_only_contain_video(link):
    entry = one_entry(title="Story", link=link, pub_date=rfc822(NOW))

    assert create_candidate(entry, "ai", "Outlet", now=NOW) is not None


@pytest.mark.parametrize(
    "title",
    [
        "Author Correction: Quantum dots in a bottle",
        "Publisher Correction: Quantum dots in a bottle",
        "Retraction Note: Quantum dots in a bottle",
        "AUTHOR CORRECTION: shouting",
        "retraction note: lower case",
        "  Author   Correction:  extra spaces",
    ],
)
def test_create_candidate_skips_correction_notices(title):
    entry = one_entry(title=title, link="https://nature.com/articles/x", pub_date=rfc822(NOW))

    assert create_candidate(entry, "science", "Nature", now=NOW) is None


@pytest.mark.parametrize(
    "title",
    [
        "Why the author correction process is broken",
        "Correction: a story about something",
        "Retraction notes pile up at journals",
        "Video games are art",
    ],
)
def test_create_candidate_keeps_titles_that_only_mention_corrections(title):
    entry = one_entry(title=title, link="https://e.com/a", pub_date=rfc822(NOW))

    assert create_candidate(entry, "science", "Outlet", now=NOW) is not None


# ---------------------------------------------------------------- fetch_feed

FEED = Feed(name="Outlet", url="https://feeds.example.com/rss")


def test_fetch_feed_returns_entries(make_mock_client):
    body = rss(item(title="A", link="https://e.com/a"), item(title="B", link="https://e.com/b"))
    client = make_mock_client(lambda request: httpx.Response(200, content=body.encode()))

    entries = fetch_feed(client, FEED)

    assert [e.title for e in entries] == ["A", "B"]


@pytest.mark.parametrize("status", [404, 500])
def test_fetch_feed_http_error_gives_empty_list(make_mock_client, status):
    client = make_mock_client(lambda request: httpx.Response(status, content=rss(item(title="A", link="https://e.com/a")).encode()))

    assert fetch_feed(client, FEED) == []


def test_fetch_feed_connect_error_gives_empty_list(make_mock_client):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    assert fetch_feed(make_mock_client(handler), FEED) == []


def test_fetch_feed_malformed_xml_does_not_raise(make_mock_client):
    body = b'<?xml version="1.0"?><rss><channel><item><title>A</title><link>https://e.com/a</link></item><item><title>broken'
    client = make_mock_client(lambda request: httpx.Response(200, content=body))

    entries = fetch_feed(client, FEED)

    assert isinstance(entries, list)


# ---------------------------------------------------------------- extract_text

ARTICLE_URL = "https://news.example.com/battery"


def test_extract_text_returns_article_paragraphs(make_mock_client, article_html):
    client = make_mock_client(lambda request: html_response(article_html))

    text = extract_text(client, ARTICLE_URL)

    assert "layered ceramic separator" in text
    assert "only been tested for a few hundred cycles" in text
    assert "All rights reserved" not in text
    assert "Subscribe to our newsletter" not in text


def test_extract_text_strips_surrounding_whitespace(make_mock_client, article_html):
    client = make_mock_client(lambda request: html_response(article_html))

    text = extract_text(client, ARTICLE_URL)

    assert text == text.strip()


@pytest.mark.parametrize("status", [403, 404, 500])
def test_extract_text_http_error_gives_empty_string(make_mock_client, article_html, status):
    client = make_mock_client(lambda request: html_response(article_html, status=status))

    assert extract_text(client, ARTICLE_URL) == ""


@pytest.mark.parametrize("content_type", ["application/pdf", "image/png", ""])
def test_extract_text_non_html_gives_empty_string(make_mock_client, article_html, content_type):
    headers = {"content-type": content_type} if content_type else {}
    client = make_mock_client(lambda request: httpx.Response(200, content=article_html, headers=headers))

    assert extract_text(client, ARTICLE_URL) == ""


def test_extract_text_accepts_xhtml_content_type(make_mock_client, article_html):
    client = make_mock_client(
        lambda request: httpx.Response(200, content=article_html, headers={"content-type": "application/xhtml+xml"})
    )

    assert "layered ceramic separator" in extract_text(client, ARTICLE_URL)


def test_extract_text_too_big_page_gives_empty_string(make_mock_client, article_html, monkeypatch):
    monkeypatch.setattr(fetch, "MAX_PAGE_BYTES", 100)
    client = make_mock_client(lambda request: html_response(article_html))

    assert extract_text(client, ARTICLE_URL) == ""


def test_extract_text_connect_error_gives_empty_string(make_mock_client):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    assert extract_text(make_mock_client(handler), ARTICLE_URL) == ""


@pytest.mark.parametrize(
    "body",
    [b"", b"<html><body></body></html>", b"<html><body><nav>Home</nav></body></html>", b"\x00\xff\xfe garbage"],
)
def test_extract_text_never_returns_none(make_mock_client, body):
    """Near-empty pages may give "" or a scrap of text, but always a str."""
    client = make_mock_client(lambda request: html_response(body))

    assert isinstance(extract_text(client, ARTICLE_URL), str)


def test_extract_text_parser_exception_gives_empty_string(make_mock_client, article_html, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("parser crashed")

    monkeypatch.setattr(fetch.trafilatura, "extract", boom)
    client = make_mock_client(lambda request: html_response(article_html))

    assert extract_text(client, ARTICLE_URL) == ""


# ---------------------------------------------------------------- collect_candidates

def feed_server(make_mock_client, feeds: dict[str, str | Exception | int]):
    """Client answering each feed URL with RSS text, an HTTP status, or a raised exception."""

    def handler(request):
        body = feeds[str(request.url)]
        if isinstance(body, Exception):
            raise body
        if isinstance(body, int):
            return httpx.Response(body)
        return httpx.Response(200, content=body.encode(), headers={"content-type": "application/rss+xml"})

    return make_mock_client(handler)


def test_collect_candidates_returns_valid_recent_entries(make_mock_client, conn):
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(
            item(title="One", link="https://a.example.com/1?utm_source=rss", pub_date=recent()),
            item(title="Two", link="https://a.example.com/2"),  # no date: falls back to now
        ),
    })
    topics = [Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),))]

    candidates, stats = collect_candidates(client, conn, topics)

    assert [c.url for c in candidates] == ["https://a.example.com/1", "https://a.example.com/2"]
    assert all(c.topic == "ai" and c.source == "A" for c in candidates)
    assert stats[("ai", "A")] == Counter(entries=2, to_download=2)


def test_collect_candidates_counts_old_and_invalid_entries(make_mock_client, conn):
    old = rfc822(datetime.now(timezone.utc) - fetch.MAX_ENTRY_AGE - timedelta(days=1))
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(
            item(title="Good", link="https://a.example.com/good", pub_date=recent()),
            item(title="Old", link="https://a.example.com/old", pub_date=old),
            item(title="No link", pub_date=recent()),
            item(link="https://a.example.com/untitled", pub_date=recent()),
        ),
    })
    topics = [Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),))]

    candidates, stats = collect_candidates(client, conn, topics)

    assert [c.url for c in candidates] == ["https://a.example.com/good"]
    assert stats[("ai", "A")] == Counter(entries=4, skipped_old_or_invalid=3, to_download=1)


def test_collect_candidates_skips_urls_already_in_db(make_mock_client, conn):
    db.insert_article(
        conn, url="https://a.example.com/stored", content_hash="h", topic="ai",
        source="A", title="Stored", published_at=datetime.now(timezone.utc),
    )
    conn.commit()
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(
            # tracking params are dropped before the DB lookup
            item(title="Stored", link="https://a.example.com/stored?utm_source=rss", pub_date=recent()),
            item(title="Fresh", link="https://a.example.com/fresh", pub_date=recent()),
        ),
    })
    topics = [Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),))]

    candidates, stats = collect_candidates(client, conn, topics)

    assert [c.url for c in candidates] == ["https://a.example.com/fresh"]
    assert stats[("ai", "A")]["known"] == 1
    assert stats[("ai", "A")]["to_download"] == 1


def test_collect_candidates_dedupes_same_url_across_feeds_first_topic_wins(make_mock_client, conn):
    shared = item(title="Shared", link="https://shared.example.com/story", pub_date=recent())
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(shared),
        "https://b.example.com/rss": rss(shared, item(title="Only B", link="https://b.example.com/x", pub_date=recent())),
    })
    topics = [
        Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),)),
        Topic(key="science", label="Science", feeds=(Feed("B", "https://b.example.com/rss"),)),
    ]

    candidates, stats = collect_candidates(client, conn, topics)

    shared_candidates = [c for c in candidates if c.url == "https://shared.example.com/story"]
    assert len(shared_candidates) == 1
    assert (shared_candidates[0].topic, shared_candidates[0].source) == ("ai", "A")
    assert stats[("science", "B")] == Counter(entries=2, known=1, to_download=1)


def test_collect_candidates_passes_feed_full_text_flag(make_mock_client, conn):
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(item(title="A", link="https://a.example.com/1", pub_date=recent())),
        "https://b.example.com/rss": rss(item(title="B", link="https://b.example.com/1", pub_date=recent())),
    })
    topics = [Topic(key="science", label="Science", feeds=(
        Feed("Full", "https://a.example.com/rss"),
        Feed("SummaryOnly", "https://b.example.com/rss", full_text=False),
    ))]

    candidates, _ = collect_candidates(client, conn, topics)

    assert {c.source: c.full_text for c in candidates} == {"Full": True, "SummaryOnly": False}


def test_collect_candidates_counts_video_and_correction_entries_as_skipped(make_mock_client, conn):
    client = feed_server(make_mock_client, {
        "https://a.example.com/rss": rss(
            item(title="Story", link="https://a.example.com/news/1", pub_date=recent()),
            item(title="Clip", link="https://a.example.com/videos/2", pub_date=recent()),
            item(title="Author Correction: X", link="https://a.example.com/news/3", pub_date=recent()),
        ),
    })
    topics = [Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),))]

    candidates, stats = collect_candidates(client, conn, topics)

    assert [c.url for c in candidates] == ["https://a.example.com/news/1"]
    assert stats[("ai", "A")] == Counter(entries=3, skipped_old_or_invalid=2, to_download=1)


@pytest.mark.parametrize("failure", [404, 500, httpx.ConnectError("refused")], ids=["404", "500", "connect-error"])
def test_collect_candidates_broken_feed_does_not_stop_others(make_mock_client, conn, failure):
    client = feed_server(make_mock_client, {
        "https://broken.example.com/rss": failure,
        "https://ok.example.com/rss": rss(item(title="OK", link="https://ok.example.com/1", pub_date=recent())),
    })
    topics = [
        Topic(key="ai", label="AI", feeds=(Feed("Broken", "https://broken.example.com/rss"), Feed("OK", "https://ok.example.com/rss"))),
    ]

    candidates, stats = collect_candidates(client, conn, topics)

    assert [c.url for c in candidates] == ["https://ok.example.com/1"]
    assert stats[("ai", "Broken")]["entries"] == 0
    assert stats[("ai", "OK")]["to_download"] == 1


# ---------------------------------------------------------------- store_article / download_and_store

def stored_rows(conn):
    return {row["url"]: row for row in conn.execute("SELECT * FROM articles")}


def test_store_article_stores_candidate_with_text(conn):
    candidate = make_candidate(1)

    assert store_article(conn, candidate, "Full article text") is True

    row = stored_rows(conn)[candidate.url]
    assert (row["topic"], row["source"], row["title"]) == ("ai", "Outlet", "Story number 1")
    assert (row["summary"], row["text"]) == ("Summary of story 1", "Full article text")
    assert row["content_hash"] == content_hash(candidate.title, "Full article text")
    assert row["published_at"] == db.to_utc_iso(NOW)


def test_store_article_empty_text_stores_empty_and_hashes_summary(conn):
    candidate = make_candidate(1)

    assert store_article(conn, candidate, "") is True

    row = stored_rows(conn)[candidate.url]
    assert row["text"] == ""
    assert row["content_hash"] == content_hash(candidate.title, candidate.summary)


def test_store_article_commits(conn, tmp_path):
    store_article(conn, make_candidate(1), "text")

    other = db.connect(tmp_path / "test.sqlite")
    try:
        assert db.count_articles(other) == {"ai": 1}
    finally:
        other.close()


def test_store_article_returns_false_for_duplicate(conn):
    store_article(conn, make_candidate(1), "text")

    assert store_article(conn, make_candidate(1), "text") is False


def article_server(make_mock_client, pages: dict[str, bytes | int]):
    """Client answering article URLs with HTML bytes or an HTTP status code."""

    def handler(request):
        page = pages[str(request.url)]
        if isinstance(page, int):
            return httpx.Response(page)
        return html_response(page)

    return make_mock_client(handler)


def test_download_and_store_stores_extracted_text(make_mock_client, conn, article_html):
    candidates = [make_candidate(1)]
    client = article_server(make_mock_client, {candidates[0].url: article_html})
    stats = defaultdict(Counter)

    download_and_store(client, conn, candidates, stats)

    row = stored_rows(conn)[candidates[0].url]
    assert "layered ceramic separator" in row["text"]
    assert stats[("ai", "Outlet")] == Counter(new=1)


def test_download_and_store_failed_extraction_still_inserts(make_mock_client, conn):
    candidates = [make_candidate(1)]
    client = article_server(make_mock_client, {candidates[0].url: 404})
    stats = defaultdict(Counter)

    download_and_store(client, conn, candidates, stats)

    row = stored_rows(conn)[candidates[0].url]
    assert row["text"] == ""
    assert row["content_hash"] == content_hash(candidates[0].title, candidates[0].summary)
    assert stats[("ai", "Outlet")] == Counter(new=1, no_text=1)


def test_download_and_store_counts_short_text(make_mock_client, conn):
    short_page = (
        b"<html><body><article><h1>Short</h1>"
        b"<p>Only a couple of sentences made it past the paywall for this story today.</p>"
        b"</article></body></html>"
    )
    candidates = [make_candidate(1)]
    client = article_server(make_mock_client, {candidates[0].url: short_page})
    stats = defaultdict(Counter)

    download_and_store(client, conn, candidates, stats)

    text = stored_rows(conn)[candidates[0].url]["text"]
    assert 0 < len(text) < fetch.MIN_TEXT_CHARS
    assert stats[("ai", "Outlet")] == Counter(new=1, short_text=1)


def test_download_and_store_identical_content_under_two_urls(make_mock_client, conn, article_html):
    first = make_candidate(1, title="Same story", url="https://a.example.com/story")
    second = make_candidate(2, title="Same story", url="https://b.example.com/copy")
    client = article_server(make_mock_client, {first.url: article_html, second.url: article_html})
    stats = defaultdict(Counter)

    download_and_store(client, conn, [first, second], stats)

    assert len(stored_rows(conn)) == 1
    assert stats[("ai", "Outlet")] == Counter(new=1, duplicate=1)


def test_download_and_store_mixed_batch_counts_per_source(make_mock_client, conn, article_html):
    candidates = [make_candidate(n, source=f"S{n % 2}") for n in range(10)]
    pages = {c.url: (article_html if n % 3 else 500) for n, c in enumerate(candidates)}
    client = article_server(make_mock_client, pages)
    stats = defaultdict(Counter)

    download_and_store(client, conn, candidates, stats)

    assert set(stored_rows(conn)) == {c.url for c in candidates}
    # n in {0, 3, 6, 9} fail: 0 and 6 are S0, 3 and 9 are S1
    assert stats[("ai", "S0")] == Counter(new=5, no_text=2)
    assert stats[("ai", "S1")] == Counter(new=5, no_text=2)


def test_download_and_store_does_not_reorder_callers_list(make_mock_client, conn, article_html):
    candidates = [make_candidate(n) for n in range(20)]
    original = list(candidates)
    client = article_server(make_mock_client, {c.url: article_html for c in candidates})

    download_and_store(client, conn, candidates, defaultdict(Counter))

    assert candidates == original


def test_download_and_store_survives_unexpected_extract_error(make_mock_client, conn, monkeypatch):
    def boom(client, url):
        raise RuntimeError("bug in extract_text")

    monkeypatch.setattr(fetch, "extract_text", boom)
    candidates = [make_candidate(1)]
    stats = defaultdict(Counter)

    download_and_store(make_mock_client(lambda request: httpx.Response(500)), conn, candidates, stats)

    assert stored_rows(conn)[candidates[0].url]["text"] == ""
    assert stats[("ai", "Outlet")] == Counter(new=1, no_text=1)


def test_download_and_store_empty_list(make_mock_client, conn):
    stats = defaultdict(Counter)

    download_and_store(make_mock_client(lambda request: httpx.Response(500)), conn, [], stats)

    assert db.count_articles(conn) == {}
    assert stats == {}


def recording_server(make_mock_client, pages: dict[str, bytes]):
    """Like article_server, but records every requested URL (in a list it returns too)."""
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return html_response(pages[str(request.url)])

    return make_mock_client(handler), requested


def test_download_and_store_summary_only_candidate_is_not_downloaded(make_mock_client, conn, monkeypatch):
    calls = []
    real_extract = fetch.extract_text
    monkeypatch.setattr(fetch, "extract_text", lambda client, url: calls.append(url) or real_extract(client, url))
    candidate = make_candidate(1, full_text=False)
    client, requested = recording_server(make_mock_client, {})

    download_and_store(client, conn, [candidate], defaultdict(Counter))

    assert requested == []
    assert calls == []


def test_download_and_store_summary_only_stores_empty_text_and_summary_hash(make_mock_client, conn):
    candidate = make_candidate(1, full_text=False)
    client, _ = recording_server(make_mock_client, {})

    download_and_store(client, conn, [candidate], defaultdict(Counter))

    row = stored_rows(conn)[candidate.url]
    assert row["text"] == ""
    assert row["summary"] == candidate.summary
    assert row["content_hash"] == content_hash(candidate.title, candidate.summary)


def test_download_and_store_summary_only_counts_new_not_no_text(make_mock_client, conn):
    candidate = make_candidate(1, full_text=False)
    client, _ = recording_server(make_mock_client, {})
    stats = defaultdict(Counter)

    download_and_store(client, conn, [candidate], stats)

    assert stats[("ai", "Outlet")] == Counter(new=1, summary_only=1)


def test_download_and_store_summary_only_duplicate_is_counted(make_mock_client, conn):
    first = make_candidate(1, full_text=False, title="Same", summary="Same summary")
    second = make_candidate(2, full_text=False, title="Same", summary="Same summary")
    client, _ = recording_server(make_mock_client, {})
    stats = defaultdict(Counter)

    download_and_store(client, conn, [first, second], stats)

    assert len(stored_rows(conn)) == 1
    assert stats[("ai", "Outlet")] == Counter(new=1, duplicate=1, summary_only=2)


def test_download_and_store_mixed_full_and_summary_only(make_mock_client, conn, article_html):
    full = [make_candidate(n, source="Full") for n in range(3)]
    summary_only = [make_candidate(n, source="Blocked", full_text=False) for n in range(3, 6)]
    candidates = [c for pair in zip(full, summary_only) for c in pair]  # interleaved
    client, requested = recording_server(make_mock_client, {c.url: article_html for c in full})
    stats = defaultdict(Counter)

    download_and_store(client, conn, candidates, stats)

    assert sorted(requested) == sorted(c.url for c in full)
    rows = stored_rows(conn)
    assert set(rows) == {c.url for c in candidates}
    assert all("layered ceramic separator" in rows[c.url]["text"] for c in full)
    assert all(rows[c.url]["text"] == "" for c in summary_only)
    assert stats[("ai", "Full")] == Counter(new=3)
    assert stats[("ai", "Blocked")] == Counter(new=3, summary_only=3)


def test_download_and_store_with_summary_only_does_not_reorder_callers_list(make_mock_client, conn, article_html):
    candidates = [make_candidate(n, full_text=bool(n % 2)) for n in range(10)]
    original = list(candidates)
    client, _ = recording_server(make_mock_client, {c.url: article_html for c in candidates})

    download_and_store(client, conn, candidates, defaultdict(Counter))

    assert candidates == original


# ---------------------------------------------------------------- ingest_all

def pipeline_server(make_mock_client, article_html):
    """Client serving two feeds (two recent items each) and their article pages."""
    feeds = {
        "https://a.example.com/rss": rss(
            item(title="A one", link="https://a.example.com/1", pub_date=recent()),
            item(title="A two", link="https://a.example.com/2", pub_date=recent()),
        ),
        "https://b.example.com/rss": rss(
            item(title="B one", link="https://b.example.com/1", pub_date=recent()),
            item(title="B old", link="https://b.example.com/old", pub_date=rfc822(datetime(2020, 1, 1, tzinfo=timezone.utc))),
        ),
    }

    def handler(request):
        url = str(request.url)
        if url in feeds:
            return httpx.Response(200, content=feeds[url].encode(), headers={"content-type": "application/rss+xml"})
        if url == "https://b.example.com/1":
            return httpx.Response(404)
        return html_response(article_html)  # titles differ, so the content hashes do too

    return make_mock_client(handler)


PIPELINE_TOPICS = [
    Topic(key="ai", label="AI", feeds=(Feed("A", "https://a.example.com/rss"),)),
    Topic(key="science", label="Science", feeds=(Feed("B", "https://b.example.com/rss"),)),
]


@pytest.fixture
def pipeline_client(make_mock_client, article_html, monkeypatch):
    client = pipeline_server(make_mock_client, article_html)
    monkeypatch.setattr(fetch, "make_client", lambda: client)
    return client


def test_ingest_all_collects_downloads_and_stores(pipeline_client, conn):
    stats = ingest_all(conn, PIPELINE_TOPICS)

    assert stats[("ai", "A")] == Counter(entries=2, to_download=2, new=2)
    assert stats[("science", "B")] == Counter(entries=2, skipped_old_or_invalid=1, to_download=1, new=1, no_text=1)
    assert set(stored_rows(conn)) == {"https://a.example.com/1", "https://a.example.com/2", "https://b.example.com/1"}


def test_ingest_all_second_run_finds_everything_known(make_mock_client, article_html, monkeypatch, conn):
    monkeypatch.setattr(fetch, "make_client", lambda: pipeline_server(make_mock_client, article_html))
    ingest_all(conn, PIPELINE_TOPICS)

    stats = ingest_all(conn, PIPELINE_TOPICS)

    assert stats[("ai", "A")] == Counter(entries=2, known=2)
    assert stats[("science", "B")] == Counter(entries=2, skipped_old_or_invalid=1, known=1)
    assert len(stored_rows(conn)) == 3


def test_ingest_all_stats_keys_are_topic_source_tuples(pipeline_client, conn):
    stats = ingest_all(conn, PIPELINE_TOPICS)

    assert set(stats) == {("ai", "A"), ("science", "B")}


def test_ingest_all_defaults_to_load_sources(pipeline_client, conn, monkeypatch):
    monkeypatch.setattr(fetch, "load_sources", lambda: PIPELINE_TOPICS[:1])

    stats = ingest_all(conn)

    assert set(stats) == {("ai", "A")}
    assert stats[("ai", "A")]["new"] == 2
