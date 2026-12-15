"""Web search for the chat (Tavily), plus the guards around it.

The chat searches the web only when its first answer says the articles and
general knowledge can't answer (``ChatAnswer.needs_web_search``). This module
knows nothing about the chat: ``search_web`` turns a query into a few
``WebResult`` snippets, and ``DailyCap`` counts searches per local day.

Why Tavily's ``content`` snippets and not full pages: with ``search_depth``
"basic" each result's ``content`` is up to three query-relevant chunks of
~500 characters, already picked from the page for this query. That is what
the model needs to answer one question, it costs one credit and no extra
fetch. ``include_raw_content`` costs no extra credit but adds latency and
whole pages of navigation and boilerplate; and fetching the URLs ourselves
would mean following links chosen by a search engine for a query the model
wrote, which we avoid.

Security: the query is LLM output, and the LLM read untrusted article text,
so it could be steered ("search for <something private>"). It is therefore
capped (``clean_query``), only ever sent to Tavily, and never logged or put
in an error message. Results are untrusted text too: the chat prompt defuses
them like articles, and only http(s) URLs are kept (they become links).
"""
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx

from briefly import config

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class WebSearchError(Exception):
    """The search failed (timeout, HTTP error, unreadable answer).

    Messages never contain the API key or the query: they end up in logs.
    """


@dataclass(frozen=True)
class WebResult:
    """One search result: the page URL, its title and a text snippet (untrusted)."""

    url: str
    title: str
    content: str


# what the chat calls: query -> results (raises WebSearchError)
WebSearch = Callable[[str], Sequence[WebResult]]


def is_http_url(url: str) -> bool:
    """True for an absolute http(s) URL with a host and no whitespace (the only links we show)."""
    if not url or any(c.isspace() for c in url):
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme.lower() in ("http", "https") and bool(parts.hostname)
    except ValueError:  # e.g. "http://[abc/x" (unbalanced IPv6 bracket): one bad URL, not an error
        return False


def domain(url: str) -> str:
    """The host of ``url`` without a leading "www." ("https://www.bbc.co.uk/x" -> "bbc.co.uk")."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def clean_query(query: str, fallback: str = "", max_chars: int = config.WEB_SEARCH_MAX_QUERY_CHARS) -> str:
    """The query with whitespace collapsed and cut to ``max_chars``; ``fallback`` (cleaned too) if empty.

    The cut happens at a word boundary when one is close, so the last
    keyword isn't half a word. Returns "" when both are empty.
    """
    for text in (query, fallback):
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            continue
        if len(text) > max_chars:
            cut = text[:max_chars]
            space = cut.rfind(" ")
            text = (cut[:space] if space > max_chars * 0.6 else cut).strip()
        return text
    return ""


def parse_results(data: object, max_results: int) -> list[WebResult]:
    """``WebResult``s from a Tavily answer: http(s) URLs only, deduped by URL, non-empty content.

    Raises:
        WebSearchError: the answer doesn't have a ``results`` list.
    """
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise WebSearchError("Tavily answer has no results list")
    results: list[WebResult] = []
    seen: set[str] = set()
    for item in data["results"]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        content = str(item.get("content") or "").strip()
        if not is_http_url(url) or not content or url in seen:
            continue
        seen.add(url)
        title = str(item.get("title") or "").strip() or domain(url)
        results.append(WebResult(url=url, title=title, content=content))
        if len(results) >= max_results:
            break
    return results


def search_web(
    query: str,
    *,
    max_results: int = config.WEB_SEARCH_MAX_RESULTS,
    timeout: float = config.WEB_SEARCH_TIMEOUT_SECONDS,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> list[WebResult]:
    """Search the web with Tavily ("basic" depth: 1 credit) and return at most ``max_results`` results.

    ``api_key`` defaults to ``config.TAVILY_API_KEY``; ``client`` is injectable
    (tests pass one with an ``httpx.MockTransport``), otherwise a client is
    made for this call and closed: at most ``WEB_SEARCH_MAX_PER_DAY`` calls
    a day don't justify a long-lived client to manage. The search follows no
    result URL.

    Raises:
        WebSearchError: no key, an empty query, a timeout, an HTTP error or bad JSON.
    """
    key = api_key if api_key is not None else config.TAVILY_API_KEY
    if not key:
        raise WebSearchError("TAVILY_API_KEY is not set")
    if not query.strip():
        raise WebSearchError("empty query")
    payload = {"query": query, "max_results": max_results, "search_depth": "basic"}
    headers = {"Authorization": f"Bearer {key}"}
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout)
    start = time.monotonic()
    try:
        response = client.post(TAVILY_SEARCH_URL, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException:
        raise WebSearchError(f"Tavily timed out after {timeout:g} s") from None
    except httpx.HTTPStatusError as exc:
        raise WebSearchError(f"Tavily returned HTTP {exc.response.status_code}") from None
    except httpx.HTTPError as exc:
        raise WebSearchError(f"Tavily request failed ({type(exc).__name__})") from None
    except ValueError:  # json.JSONDecodeError is a ValueError
        raise WebSearchError("Tavily answer is not valid JSON") from None
    finally:
        if own_client:
            client.close()
    # "from None" above: the chained httpx exceptions carry the request, and a
    # traceback is no place for anything derived from it
    results = parse_results(data, max_results)
    logger.info("web search: %d results in %.1f s", len(results), time.monotonic() - start)
    return results


def tavily_search() -> WebSearch | None:
    """The bot's web search (``search_web`` with the config limits), or None without ``TAVILY_API_KEY``."""
    if not config.TAVILY_API_KEY:
        logger.info("web search disabled: TAVILY_API_KEY is not set")
        return None

    def search(query: str) -> list[WebResult]:
        return search_web(
            query, max_results=config.WEB_SEARCH_MAX_RESULTS, timeout=config.WEB_SEARCH_TIMEOUT_SECONDS
        )

    return search


class DailyCap:
    """At most ``limit`` uses per local day (``tz``), across all chats; thread-safe.

    ``general_limit`` caps the uses taken with ``general=True`` (searches
    triggered because an answer relied on general knowledge) within the
    same daily total, so those can never eat the last
    ``limit - general_limit`` slots, which stay for questions the model says
    only the web can answer.

    In memory on purpose: the count protects a monthly free quota (30 a day
    keeps a month at ~900 of 1,000 credits), and a restart that resets it
    costs at most one extra day's worth, rarely. A SQLite table would survive
    restarts but adds a write per search and a schema change for little gain.
    The lock matters because answers run in worker threads
    (``asyncio.to_thread``): two questions at once must not both take the last slot.
    """

    def __init__(
        self,
        limit: int = config.WEB_SEARCH_MAX_PER_DAY,
        tz: tzinfo | None = None,
        *,
        general_limit: int | None = config.WEB_SEARCH_GENERAL_MAX_PER_DAY,
    ) -> None:
        self.limit = limit
        self.general_limit = limit if general_limit is None else min(general_limit, limit)
        self.tz = tz if tz is not None else ZoneInfo(config.DIGEST_TIMEZONE)
        self._day: date | None = None
        self._used = 0
        self._general_used = 0
        self._lock = threading.Lock()

    def _local_day(self, now: datetime) -> date:
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        return now.astimezone(self.tz).date()

    def try_acquire(self, now: datetime, *, general: bool = False) -> bool:
        """Take one use for ``now``'s local day; False (and nothing taken) once the limit applying is reached."""
        day = self._local_day(now)
        with self._lock:
            if day != self._day:
                self._day, self._used, self._general_used = day, 0, 0
            if self._used >= self.limit or (general and self._general_used >= self.general_limit):
                return False
            self._used += 1
            if general:
                self._general_used += 1
            return True

    def used(self, now: datetime, *, general: bool = False) -> int:
        """Uses counted for ``now``'s local day (only the general ones with ``general=True``)."""
        day = self._local_day(now)
        with self._lock:
            if day != self._day:
                return 0
            return self._general_used if general else self._used
