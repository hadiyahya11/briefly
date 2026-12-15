"""Telegram message formatting for digests and chat answers: pure functions, no I/O.

Messages use Telegram's **HTML** parse mode rather than MarkdownV2: HTML only
needs ``<``, ``>``, ``&`` (and ``"`` in attributes) escaped, which
``html.escape`` does, while MarkdownV2 has 18 reserved characters that are
easy to miss in headlines like "GPT-5.5 (beta)!". Everything that comes from
the database or the LLM is escaped; only the tags written here are markup.

Each story is sent as its own message so the user can reply to one story.
The text is capped (``config.STORY_MAX_*``) so a story stays well under
Telegram's 4096-character limit; ``split_message`` is the safety net for
anything longer and only cuts where no HTML element is open.
"""
import html
import re
import sqlite3
from collections.abc import Sequence
from datetime import date

from briefly import config
from briefly.db import StoredStory
from briefly.web.search import WebResult, domain, is_http_url

REPLY_HINT = "Reply to this message to ask about this story."
# provenance label above a chat answer, keyed by ChatReply.source
SOURCE_LABELS = {
    "articles": "📰 From the articles",
    "general": "ℹ️ General knowledge, not from the articles",
    "web": "🌐 From the web",
    "mixed": "📰 + ℹ️ From the articles plus general knowledge",
}
# "mixed" when web results are cited too (articles + web, maybe general knowledge)
MIXED_WEB_LABEL = "📰 + 🌐 From the articles and the web"
# a web search was needed but couldn't run or didn't help (disabled, daily cap, error, no results)
WEB_SEARCH_NOTE = "🌐 A web search could tell more, but it isn't available right now."
# a web search ran, but the answer cited none of its results
WEB_SEARCH_NOTHING_NOTE = "🌐 Searched the web, but found nothing relevant."
CHAT_MAX_WEB_LINKS = config.WEB_SEARCH_MAX_RESULTS
ELLIPSIS = "…"


def truncate(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters, at a word boundary, with "…".

    Applied to plain text *before* escaping, so a cut can't land inside an
    HTML entity.
    """
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - len(ELLIPSIS)]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]  # don't end on half a word
    return cut.rstrip(" ,;:.-") + ELLIPSIS


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def _bullets(title: str, items: Sequence[str]) -> str:
    """"<b>Agree</b>" and one "• item" line per item (at most ``STORY_MAX_BULLETS``)."""
    lines = [f"<b>{title}</b>"]
    lines += [
        f"• {_esc(truncate(item, config.STORY_MAX_BULLET_CHARS))}"
        for item in items[: config.STORY_MAX_BULLETS]
    ]
    return "\n".join(lines)


def source_links(
    story: StoredStory, articles: Sequence[sqlite3.Row], limit: int = config.STORY_MAX_SOURCE_LINKS
) -> list[str]:
    """``<a href="url">Outlet</a>`` links: one per outlet, cited articles first, at most ``limit``.

    One link per outlet rather than per article: "BBC · BBC · BBC" says less
    than three different outlets, and the cross-source angle is the point.
    Within the cited (then uncited) group, articles keep the story's cluster
    order. Only http(s) URLs are linked (they come from RSS feeds, so a
    ``javascript:`` link is unlikely but cheap to rule out); the URL is escaped
    with ``quote=True`` because it sits inside a quoted attribute.
    """
    by_id = {row["id"]: row for row in articles}
    cited = set(story.cited_ids)
    order = [i for i in story.article_ids if i in cited] + [i for i in story.article_ids if i not in cited]
    order += [i for i in story.cited_ids if i not in order]  # cited ids missing from article_ids
    return outlet_links([by_id[i] for i in order if i in by_id], limit)


def outlet_links(rows: Sequence[sqlite3.Row], limit: int = config.STORY_MAX_SOURCE_LINKS) -> list[str]:
    """``<a href="url">Outlet</a>`` links for ``rows`` in order: each outlet's first article, at most ``limit``.

    The shared core of ``source_links`` (digest stories) and
    ``format_chat_answer`` (chat answers).
    """
    links: list[str] = []
    seen_sources: set[str] = set()
    for row in rows:
        if row["source"] in seen_sources:
            continue
        if not str(row["url"]).lower().startswith(("http://", "https://")):
            continue
        seen_sources.add(row["source"])
        links.append(f'<a href="{html.escape(row["url"], quote=True)}">{_esc(row["source"])}</a>')
        if len(links) >= limit:
            break
    return links


def format_story(story: StoredStory, articles: Sequence[sqlite3.Row], *, rank: int, topic_label: str) -> str:
    """One story as a Telegram HTML message.

    Layout: bold "rank. headline", the summary, "Agree" / "Differ" bullets
    (only when present), the source links, then an italic footer with the
    topic and the reply hint. ``articles`` are the story's article rows (any
    order, extra rows ignored); the ones missing are simply not linked.
    Every HTML element opens and closes on one line, so ``split_message``
    can always cut between lines.
    """
    blocks = [
        f"<b>{rank}. {_esc(truncate(story.headline, config.STORY_MAX_HEADLINE_CHARS))}</b>",
        _esc(truncate(story.summary, config.STORY_MAX_SUMMARY_CHARS)),
    ]
    comparison = []
    if story.agreements:
        comparison.append(_bullets("Agree", story.agreements))
    if story.differences:
        comparison.append(_bullets("Differ", story.differences))
    if comparison:
        blocks.append("\n".join(comparison))
    links = source_links(story, articles)
    if links:
        blocks.append("Sources: " + " · ".join(links))
    blocks.append(f"<i>{_esc(topic_label)} · {REPLY_HINT}</i>")
    return "\n\n".join(blocks)


def format_digest_header(
    topic_label: str, day: date, n_stories: int, *, window_hours: float = config.CLUSTER_WINDOW_HOURS
) -> str:
    """The message sent before a topic's stories, e.g. "<b>AI & Tech</b> · Monday 14 December".

    With no stories it says so in the same message, so an empty topic is one
    line rather than a header followed by nothing.
    """
    title = f"<b>{_esc(topic_label)}</b> · {day:%A} {day.day} {day:%B %Y}"
    if n_stories == 0:
        return f"{title}\nNo stories in the last {window_hours:g} h."
    plural = "story" if n_stories == 1 else "stories"
    return f"{title}\nTop {n_stories} {plural}. Reply to any story to ask about it."


def web_links(results: Sequence[WebResult], limit: int = CHAT_MAX_WEB_LINKS) -> list[str]:
    """``<a href="url">domain</a>`` links for web results: http(s) only, one per domain, at most ``limit``.

    The link text is the domain, not the page title: it's short, it says
    who is speaking (the answer attributes web facts to the site), and a
    title is attacker-controlled text that could pose as something else.
    """
    links: list[str] = []
    seen: set[str] = set()
    for result in results:
        site = domain(result.url) if is_http_url(result.url) else ""
        if not site or site in seen:
            continue
        seen.add(site)
        links.append(f'<a href="{html.escape(result.url, quote=True)}">{_esc(site)}</a>')
        if len(links) >= limit:
            break
    return links


def chat_label(source: str | None, *, with_web: bool = False) -> str | None:
    """The provenance label for ``source``; "mixed" with web links gets ``MIXED_WEB_LABEL``."""
    if source == "mixed" and with_web:
        return MIXED_WEB_LABEL
    return SOURCE_LABELS.get(source)


def format_chat_answer(
    answer: str,
    cited_articles: Sequence[sqlite3.Row],
    *,
    source: str | None = None,
    needs_web_search: bool = False,
    web_results: Sequence[WebResult] = (),
    web_found_nothing: bool = False,
    max_chars: int = config.CHAT_MAX_ANSWER_CHARS,
) -> str:
    """A chat answer as Telegram HTML: a provenance label, the escaped answer, then source links.

    ``source`` ("articles" / "general" / "web" / "mixed", from ``ChatReply``)
    adds a bold label line on top, so the user knows what to trust before
    reading; ``None`` or an unknown value adds none (callers that don't
    track provenance). "mixed" reads "articles and the web" when web results
    are linked, else "articles plus general knowledge". ``needs_web_search``
    means "a web search was needed and didn't happen": it adds
    ``WEB_SEARCH_NOTE`` in italics at the end (the bot passes
    ``ChatReply.web_search_unavailable``). ``web_found_nothing`` (a search
    ran but nothing from it was cited, ``ChatReply.web_search_found_nothing``)
    adds ``WEB_SEARCH_NOTHING_NOTE`` instead, so the user knows the web was
    tried. The label is presentation only:
    the stored chat history keeps the bare answer, so labels never pile up
    in later prompts.

    The answer is plain text from the LLM, so it's escaped like everything
    else and capped at ``max_chars`` (before escaping). Blank-line paragraphs
    are kept and runs of blank lines collapsed, so ``split_message`` has
    clean places to cut if the text plus label and links ever passes
    Telegram's limit. Sources are one link per outlet in citation order; no
    line when nothing linkable was cited (e.g. "the articles don't say").
    ``web_results`` (the cited ones) follow on a "Web:" line, one link per
    domain.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", truncate(answer, max_chars)) if p.strip()]
    blocks = [_esc(p) for p in paragraphs]
    web = web_links(web_results)
    label = chat_label(source, with_web=bool(web))
    if label:
        blocks.insert(0, f"<b>{_esc(label)}</b>")
    link_lines = []
    links = outlet_links(cited_articles)
    if links:
        link_lines.append("<i>Sources:</i> " + " · ".join(links))
    if web:
        link_lines.append("<i>Web:</i> " + " · ".join(web))
    if link_lines:  # one block: the two lines belong together
        blocks.append("\n".join(link_lines))
    if needs_web_search:
        blocks.append(f"<i>{_esc(WEB_SEARCH_NOTE)}</i>")
    elif web_found_nothing:
        blocks.append(f"<i>{_esc(WEB_SEARCH_NOTHING_NOTE)}</i>")
    return "\n\n".join(blocks)


# --- splitting -------------------------------------------------------------

# Atomic pieces of a message: a tag, an entity, a paragraph break, a newline,
# other whitespace, a run of plain text (capped so one giant "word" can still
# be cut), or a stray character. A cut only ever happens between two tokens.
_TOKEN_RE = re.compile(r"<[^<>]*>|&#?\w+;|\n{2,}|\n|[^\S\n]+|[^<&\s]{1,100}|.", re.DOTALL)
_TAG_RE = re.compile(r"<[^<>]*>")


def _cut_priority(token: str) -> int:
    """How good a place "just after ``token``" is to cut: paragraph > line > space > anywhere."""
    if token.startswith("\n\n"):
        return 3
    if token == "\n":
        return 2
    if token.isspace():
        return 1
    return 0


def _depth_change(token: str) -> int:
    if not token.startswith("<") or len(token) < 3:
        return 0
    return -1 if token.startswith("</") else 1


def split_message(text: str, limit: int = config.TELEGRAM_MAX_MESSAGE_CHARS) -> list[str]:
    """Split HTML ``text`` into non-empty chunks of at most ``limit`` characters.

    Each chunk is the longest prefix that fits, cut at the best boundary
    available: a paragraph break, else a line break, else a space, else any
    token boundary. Cuts are only made where no element is open (``<b>`` /
    ``<a>`` / ``<i>`` depth 0) and never inside a tag or an entity, so every
    chunk is valid HTML on its own. If a single element is longer than the
    limit (no safe cut at all), the rest of the text loses its tags and is
    split as plain text: losing bold beats Telegram rejecting the message.

    The limit counts characters of the HTML source, which is stricter than
    Telegram's (it counts the text after parsing), so chunks always fit.
    """
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    tokens = _TOKEN_RE.findall(text)
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        length, depth, i = 0, 0, start
        best: dict[int, int] = {}  # priority -> latest token index to cut before
        while i < len(tokens) and length + len(tokens[i]) <= limit:
            length += len(tokens[i])
            depth = max(0, depth + _depth_change(tokens[i]))
            i += 1
            if depth == 0:
                best[_cut_priority(tokens[i - 1])] = i
        if i == len(tokens):  # the rest fits
            cut = i
        elif best:
            cut = best[max(best)]
        else:
            rest = "".join(tokens[start:])
            if _TAG_RE.search(rest):  # one element longer than the limit: drop the markup, retry
                tokens = tokens[:start] + _TOKEN_RE.findall(_TAG_RE.sub("", rest))
            else:  # one token longer than the limit (only with a tiny limit): cut it by characters
                token = tokens[start]
                tokens[start:start + 1] = [token[:limit], token[limit:]]
            continue
        chunk = "".join(tokens[start:cut]).strip()
        if chunk:
            chunks.append(chunk)
        start = cut
    return chunks
