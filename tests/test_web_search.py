"""Tests for briefly.web.search: Tavily request/parsing, query cleaning and the daily cap.

No network: Tavily is an ``httpx.MockTransport``; the key is a fake string.
"""
import json
import logging
import threading
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from briefly import config
from briefly.web import search as web
from briefly.web.search import DailyCap, WebResult, WebSearchError, clean_query, parse_results, search_web

KEY = "tvly-FAKEKEY-for-tests-0123"
QUERY = "zqxquerymarker artemis launch date"


def tavily_handler(results=None, *, status=200, body=None, seen=None):
    """A MockTransport handler answering like Tavily; requests are appended to ``seen``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if body is not None:
            return httpx.Response(status, content=body, headers={"content-type": "application/json"})
        return httpx.Response(status, json={"results": results or []})

    return handler


def item(url="https://example.com/a", title="A title", content="Some content."):
    return {"url": url, "title": title, "content": content}


# --- search_web: request shape -------------------------------------------------------


def test_search_web_sends_bearer_key_and_basic_query(make_mock_client):
    seen = []
    client = make_mock_client(tavily_handler([item()], seen=seen))

    search_web(QUERY, api_key=KEY, client=client, max_results=4)

    (request,) = seen
    assert request.method == "POST"
    assert str(request.url) == web.TAVILY_SEARCH_URL
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {"query": QUERY, "max_results": 4, "search_depth": "basic"}


def test_search_web_key_not_in_body(make_mock_client):
    seen = []
    search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler([item()], seen=seen)))

    assert KEY not in seen[0].content.decode()


def test_search_web_uses_config_key_by_default(make_mock_client, monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", KEY)
    seen = []

    search_web(QUERY, client=make_mock_client(tavily_handler([item()], seen=seen)))

    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_search_web_default_max_results_is_config(make_mock_client):
    seen = []
    search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler([item()], seen=seen)))

    assert json.loads(seen[0].content)["max_results"] == config.WEB_SEARCH_MAX_RESULTS


# --- search_web: parsing ------------------------------------------------------------


def test_search_web_parses_results_in_order(make_mock_client):
    client = make_mock_client(tavily_handler([
        item("https://a.example/1", "First", "  one  "),
        item("https://b.example/2", "Second", "two"),
    ]))

    results = search_web(QUERY, api_key=KEY, client=client)

    assert results == [
        WebResult(url="https://a.example/1", title="First", content="one"),
        WebResult(url="https://b.example/2", title="Second", content="two"),
    ]


def test_search_web_keeps_only_http_urls(make_mock_client):
    client = make_mock_client(tavily_handler([
        item("javascript:alert(1)"), item("ftp://x.example/f"), item("/relative/path"),
        item("https://ok.example/x"), item("http://plain.example/y"), item(""), item("https://has space.example/"),
    ]))

    results = search_web(QUERY, api_key=KEY, client=client, max_results=10)

    assert [r.url for r in results] == ["https://ok.example/x", "http://plain.example/y"]


def test_search_web_dedupes_by_url(make_mock_client):
    client = make_mock_client(tavily_handler([
        item("https://a.example/1", content="first"), item("https://a.example/1", content="dup"),
        item("https://a.example/2"),
    ]))

    results = search_web(QUERY, api_key=KEY, client=client)

    assert [(r.url, r.content) for r in results] == [("https://a.example/1", "first"), ("https://a.example/2", "Some content.")]


@pytest.mark.parametrize("content", ["", "   ", None])
def test_search_web_skips_empty_content(make_mock_client, content):
    client = make_mock_client(tavily_handler([item("https://a.example/1", content=content), item("https://b.example/2")]))

    assert [r.url for r in search_web(QUERY, api_key=KEY, client=client)] == ["https://b.example/2"]


@pytest.mark.parametrize("title", ["", "  ", None])
def test_search_web_title_falls_back_to_domain(make_mock_client, title):
    client = make_mock_client(tavily_handler([item("https://www.bbc.co.uk/news/1", title=title)]))

    (result,) = search_web(QUERY, api_key=KEY, client=client)

    assert result.title == "bbc.co.uk"


def test_search_web_caps_results_at_max_results(make_mock_client):
    client = make_mock_client(tavily_handler([item(f"https://a.example/{i}") for i in range(10)]))

    assert len(search_web(QUERY, api_key=KEY, client=client, max_results=3)) == 3


def test_search_web_skips_non_dict_items(make_mock_client):
    client = make_mock_client(tavily_handler(["junk", None, 3, item()]))

    assert [r.url for r in search_web(QUERY, api_key=KEY, client=client)] == ["https://example.com/a"]


def test_search_web_empty_results_is_empty_list(make_mock_client):
    assert search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler([]))) == []


# --- search_web: errors -------------------------------------------------------------


def assert_clean_error(excinfo):
    """The error message (and its chain) carry neither the key nor the query."""
    message = str(excinfo.value)
    assert KEY not in message
    assert "zqxquerymarker" not in message
    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_search_web_http_error_raises_web_search_error(make_mock_client, status):
    client = make_mock_client(tavily_handler(status=status, body=b'{"detail": "nope"}'))

    with pytest.raises(WebSearchError, match=f"HTTP {status}") as excinfo:
        search_web(QUERY, api_key=KEY, client=client)
    assert_clean_error(excinfo)


def test_search_web_bad_json_raises(make_mock_client):
    with pytest.raises(WebSearchError, match="not valid JSON") as excinfo:
        search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler(body=b"<html>oops")))
    assert_clean_error(excinfo)


@pytest.mark.parametrize("body", [b"{}", b'{"results": "x"}', b"[]", b"null", b'{"results": null}'])
def test_search_web_missing_results_list_raises(make_mock_client, body):
    with pytest.raises(WebSearchError, match="no results list") as excinfo:
        search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler(body=body)))
    assert_clean_error(excinfo)


def test_search_web_timeout_raises(make_mock_client):
    def handler(request):
        raise httpx.ReadTimeout(f"timed out for {request.url}", request=request)

    with pytest.raises(WebSearchError, match="timed out after 7 s") as excinfo:
        search_web(QUERY, api_key=KEY, client=make_mock_client(handler), timeout=7)
    assert_clean_error(excinfo)


def test_search_web_connect_error_raises(make_mock_client):
    def handler(request):
        raise httpx.ConnectError(f"cannot reach {request.headers['authorization']}", request=request)

    with pytest.raises(WebSearchError, match="ConnectError") as excinfo:
        search_web(QUERY, api_key=KEY, client=make_mock_client(handler))
    assert_clean_error(excinfo)


@pytest.mark.parametrize("key", ["", None])
def test_search_web_without_key_raises_before_any_request(make_mock_client, monkeypatch, key):
    monkeypatch.setattr(config, "TAVILY_API_KEY", None)
    seen = []

    with pytest.raises(WebSearchError, match="TAVILY_API_KEY"):
        search_web(QUERY, api_key=key, client=make_mock_client(tavily_handler([item()], seen=seen)))
    assert seen == []


@pytest.mark.parametrize("query", ["", "   \n"])
def test_search_web_empty_query_raises_before_any_request(make_mock_client, query):
    seen = []

    with pytest.raises(WebSearchError, match="empty query"):
        search_web(query, api_key=KEY, client=make_mock_client(tavily_handler([item()], seen=seen)))
    assert seen == []


def test_search_web_does_not_close_an_injected_client(make_mock_client):
    client = make_mock_client(tavily_handler([item()]))

    search_web(QUERY, api_key=KEY, client=client)

    assert not client.is_closed


def test_search_web_logs_count_but_not_query_or_key(make_mock_client, caplog):
    with caplog.at_level(logging.DEBUG):
        search_web(QUERY, api_key=KEY, client=make_mock_client(tavily_handler([item()])))

    assert "1 results" in caplog.text
    assert "zqxquerymarker" not in caplog.text
    assert KEY not in caplog.text


# --- is_http_url / domain / malformed URLs ---------------------------------------------


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://example.com/x", True),
        ("HTTP://Example.com", True),
        ("http://[::1]/x", True),
        ("http://[abc/x", False),  # unbalanced IPv6 bracket: urlsplit raises
        ("https://", False),
        ("https:///path", False),
        ("ftp://example.com", False),
        ("javascript:alert(1)", False),
        ("//example.com/x", False),
        ("https://exa mple.com", False),
        ("https://example.com/\n", False),
        ("", False),
    ],
)
def test_is_http_url(url, expected):
    assert web.is_http_url(url) is expected


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.bbc.co.uk/news", "bbc.co.uk"),
        ("https://WWW.Example.COM/x", "example.com"),
        ("https://news.example.com", "news.example.com"),
        ("https://wwwx.example.com", "wwwx.example.com"),
        ("http://[abc/x", ""),
        ("not a url", ""),
    ],
)
def test_domain(url, expected):
    assert web.domain(url) == expected


def test_parse_results_drops_only_the_malformed_url():
    data = {"results": [item("http://[abc/x"), item("https://ok.example/1")]}

    assert [r.url for r in parse_results(data, 5)] == ["https://ok.example/1"]


# --- clean_query ----------------------------------------------------------------------


def test_clean_query_collapses_whitespace():
    assert clean_query("  nasa \n\t artemis   launch ") == "nasa artemis launch"


def test_clean_query_short_query_unchanged():
    assert clean_query("a b c") == "a b c"


def test_clean_query_caps_at_200_chars_on_a_word_boundary():
    query = " ".join(["word"] * 100)  # 499 chars

    cleaned = clean_query(query)

    assert len(cleaned) <= 200 == config.WEB_SEARCH_MAX_QUERY_CHARS
    assert cleaned.split() == ["word"] * len(cleaned.split())  # no half word
    assert len(cleaned) > 190


def test_clean_query_cuts_at_a_space_past_60_percent():
    assert clean_query("x" * 150 + " " + "y" * 100) == "x" * 150


def test_clean_query_cuts_hard_when_the_last_space_is_too_early():
    """A space before 60% of the cap would throw away too much: cut mid-word instead."""
    cleaned = clean_query("x" * 100 + " " + "y" * 200)

    assert cleaned == "x" * 100 + " " + "y" * 99
    assert len(cleaned) == 200


def test_clean_query_single_long_word_is_cut_hard():
    assert clean_query("z" * 500) == "z" * 200


def test_clean_query_exactly_max_chars_is_kept():
    query = "a" * 200
    assert clean_query(query) == query


@pytest.mark.parametrize("query", ["", "   ", "\n\t", None])
def test_clean_query_falls_back_when_empty(query):
    assert clean_query(query, "  headline   question ") == "headline question"


def test_clean_query_fallback_is_capped_too():
    assert len(clean_query("", "w " * 300)) <= 200


def test_clean_query_both_empty_is_empty():
    assert clean_query("  ", "") == ""


def test_clean_query_custom_max_chars():
    assert clean_query("alpha beta gamma", max_chars=12) == "alpha beta"


# --- tavily_search ------------------------------------------------------------------


@pytest.mark.parametrize("key", [None, ""])
def test_tavily_search_without_key_is_none(monkeypatch, key):
    monkeypatch.setattr(config, "TAVILY_API_KEY", key)

    assert web.tavily_search() is None


def test_tavily_search_with_key_calls_search_web_with_config_limits(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", KEY)
    calls = []
    monkeypatch.setattr(web, "search_web", lambda q, **kw: calls.append((q, kw)) or [])

    search = web.tavily_search()
    search("q")

    assert calls == [("q", {"max_results": config.WEB_SEARCH_MAX_RESULTS,
                            "timeout": config.WEB_SEARCH_TIMEOUT_SECONDS})]


# --- DailyCap -----------------------------------------------------------------------

# 2026-12-14 is in winter time: Paris is UTC+1, so local midnight is 23:00 UTC the day before
DAY = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
BEFORE_PARIS_MIDNIGHT = datetime(2026, 12, 14, 22, 59, 59, tzinfo=timezone.utc)
AT_PARIS_MIDNIGHT = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)


def take(cap, n, now=DAY, *, general=False):
    return [cap.try_acquire(now, general=general) for _ in range(n)]


def test_daily_cap_defaults_are_config():
    cap = DailyCap()

    assert (cap.limit, cap.general_limit) == (config.WEB_SEARCH_MAX_PER_DAY, config.WEB_SEARCH_GENERAL_MAX_PER_DAY)
    assert (cap.limit, cap.general_limit) == (30, 20)
    assert str(cap.tz) == "Europe/Paris"


def test_daily_cap_allows_up_to_limit_then_refuses():
    cap = DailyCap(3, general_limit=None)

    assert take(cap, 5) == [True, True, True, False, False]
    assert cap.used(DAY) == 3


def test_daily_cap_general_sub_limit():
    cap = DailyCap(5, general_limit=2)

    assert take(cap, 3, general=True) == [True, True, False]
    assert cap.used(DAY, general=True) == 2
    assert cap.used(DAY) == 2


def test_daily_cap_flag_searches_can_use_the_reserved_slots():
    cap = DailyCap(5, general_limit=2)
    take(cap, 2, general=True)

    assert take(cap, 4) == [True, True, True, False]
    assert cap.used(DAY) == 5


def test_daily_cap_flag_searches_count_against_general_too():
    """General searches share the total: once flag searches use it up, general ones are refused."""
    cap = DailyCap(3, general_limit=2)
    take(cap, 3)

    assert cap.try_acquire(DAY, general=True) is False
    assert cap.used(DAY, general=True) == 0


def test_daily_cap_refusal_takes_nothing():
    cap = DailyCap(2, general_limit=1)
    take(cap, 1, general=True)

    assert cap.try_acquire(DAY, general=True) is False
    assert cap.used(DAY) == 1 and cap.used(DAY, general=True) == 1


def test_daily_cap_general_limit_above_limit_is_clamped():
    assert DailyCap(3, general_limit=10).general_limit == 3


def test_daily_cap_none_general_limit_means_total():
    assert DailyCap(4, general_limit=None).general_limit == 4


def test_daily_cap_resets_at_paris_midnight():
    cap = DailyCap(1, general_limit=None)
    assert cap.try_acquire(DAY)
    assert cap.try_acquire(BEFORE_PARIS_MIDNIGHT) is False  # still the 14th in Paris

    assert cap.try_acquire(AT_PARIS_MIDNIGHT) is True  # the 15th in Paris (22:00 UTC is not)
    assert cap.used(AT_PARIS_MIDNIGHT) == 1


def test_daily_cap_used_is_zero_on_another_day():
    cap = DailyCap(5)
    take(cap, 2)

    assert cap.used(AT_PARIS_MIDNIGHT) == 0
    assert cap.used(DAY) == 2  # asking doesn't reset


def test_daily_cap_resets_general_count_too():
    cap = DailyCap(5, general_limit=1)
    take(cap, 1, general=True)

    assert cap.try_acquire(AT_PARIS_MIDNIGHT, general=True) is True


def test_daily_cap_day_follows_given_timezone():
    cap = DailyCap(1, tz=timezone(timedelta(hours=-5)), general_limit=None)
    cap.try_acquire(datetime(2026, 12, 15, 4, 59, tzinfo=timezone.utc))  # still the 14th at UTC-5

    assert cap.try_acquire(datetime(2026, 12, 15, 5, 0, tzinfo=timezone.utc)) is True


def test_daily_cap_rejects_naive_now_in_try_acquire():
    with pytest.raises(ValueError, match="timezone-aware"):
        DailyCap().try_acquire(datetime(2026, 12, 14, 10))


def test_daily_cap_rejects_naive_now_in_used():
    with pytest.raises(ValueError, match="timezone-aware"):
        DailyCap().used(datetime(2026, 12, 14, 10))


@pytest.mark.parametrize("general", [False, True])
def test_daily_cap_is_thread_safe(general):
    cap = DailyCap(30, general_limit=20)
    granted = []
    start = threading.Barrier(40)

    def worker():
        start.wait()
        for _ in range(10):
            if cap.try_acquire(DAY, general=general):
                granted.append(1)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    expected = 20 if general else 30
    assert len(granted) == expected
    assert cap.used(DAY) == expected
