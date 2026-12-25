"""Answer a question about one digest story (RAG over the story's cluster plus the archive).

Context for one question, in order of trust:

1. **The story's own articles** (the cluster the digest summarised): the
   primary source. At most ``CHAT_MAX_STORY_ARTICLES``, cited ones first and
   one per outlet first, so the comparison across sources survives the cap.
2. **Background from the archive:** ``hybrid_search`` over the same topic and
   the last ``ARTICLE_RETENTION_DAYS``, excluding the cluster itself. The
   query is the headline plus the question: the question alone ("why does
   it matter?") often has no topical words, the headline always does. Only
   articles above a dense similarity floor qualify, so an archive with
   nothing related gives no background. A failing search only costs the
   background (logged), never the answer.
3. **The conversation so far** about this story in this chat (the last
   ``CHAT_HISTORY_TURNS`` turns), so follow-ups like "and the other one?"
   resolve.

Then a structured LLM call (``ChatAnswer``), and its cited ids are
checked against the ids actually put in the prompt: an id the model invents
(or copies from an article text) is dropped rather than turned into a link.
The answer may use general knowledge for definitions and background (never
for story facts); ``source`` says which, and is sanity-checked against the
citations (``reconcile_source``).

**Web search (two stages).** When that first answer sets
``needs_web_search``, or the question itself asks for a search
(``asks_for_search``: "check online", "what happened next", "any news"...,
decided in code because Flash-Lite answers those from the articles and
never flags them), or the answer relies on general knowledge (source
"general" or "mixed", with ``WEB_SEARCH_ON_GENERAL_KNOWLEDGE``: the model
rarely flags niche terms it can describe vaguely), and a search function
is configured and the daily cap allows it, the model's ``search_query``
(or else the question; capped, never logged) goes to the web search, and
a **second** call gets the same prompt plus a ``<web>`` block of results.
Its ``needs_web_search`` is ignored: at most two LLM calls and one search
per question, no loops. Whenever the search can't help (disabled, capped,
skipped because the first call was already slow, failed, no results, or
the second call fails for any reason), the first answer is returned as it
is (``ChatReply.web_search``); the bot then says a web search would help
but isn't available only if the model flagged it, or the user asked for
one and search is configured. A chat that used up its own daily searches
(``allow_web=False``, the bot's per-user cap) is treated like the global
cap: status "capped". The first call always runs without web results, so
an answer purely from the articles costs one call and no search credit.

``answer_question`` doesn't save anything: the caller records the turns only
once the answer has been delivered, so a failed send leaves no half-turn in
the history.
"""
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from typing import Literal

from qdrant_client import QdrantClient

from briefly import config, db
from briefly.bot.format import truncate
from briefly.index.store import hybrid_search
from briefly.llm.client import LLMClient, LLMError
from briefly.llm.prompts import CHAT_SYSTEM, build_chat_prompt
from briefly.llm.schemas import ChatAnswer, Source
from briefly.web.search import DailyCap, WebResult, WebSearch, WebSearchError, clean_query, is_http_url

logger = logging.getLogger(__name__)

# what happened to the web search for one question (ChatReply.web_search, logged)
WebSearchStatus = Literal["not-needed", "disabled", "capped", "skipped", "failed", "empty", "used"]
# why a search was attempted, in order of precedence: the model's needs_web_search
# flag, the question asking for one (asks_for_search), a first answer relying on
# general knowledge (config.WEB_SEARCH_ON_GENERAL_KNOWLEDGE), or not at all
WebTrigger = Literal["flag", "asked", "general", "none"]

# An explicit request for a search, or a phrase meaning "news newer than the
# articles". Each match can spend one of the user's daily searches, so a bare
# word is never enough: "search", "google" and "check" need a request form
# ("search for", "google it", "check online"), and "latest" needs news/updates
# ("Is this the latest version?" doesn't count). Ordinary words like "now",
# "today", "currently" and "this week" don't count either: they're too common.
_ASKS_FOR_SEARCH = re.compile(
    r"""\b(?:
        check\s+(?:it\s+|that\s+|this\s+)?(?:online|on\s+the\s+(?:web|internet)|the\s+(?:web|internet|news)|for\s+(?:news|updates?))
      | search\s+(?:for|online|the\s+(?:web|internet)|it|that|this)
      | (?:do|run)\s+a\s+(?:web\s+)?search
      | web\s+search
      | google\s+(?:it|that|this|for)
      | look\s+(?:it\s+)?up
      | look\s+online
      | latest\s+(?:news|updates?|developments?|on)
      | what'?s\s+the\s+latest
      | (?:any|latest|new)\s+(?:news|updates?)
      | recent\s+news
      | what\s+happen(?:ed|s)\s+next
      | what\s+happened\s+(?:since|then|later)
      | what\s+happened\s+after\s+(?:that|this)
      | since\s+then
      | right\s+now
      | as\s+of\s+(?:now|today)
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)


def asks_for_search(question: str) -> bool:
    """Whether the user's question itself asks for a web search or for news newer than the articles.

    Decided in code, on the question only: the chat model (Flash-Lite)
    answers "check what happened next" from what the articles say happened
    after the event, and never sets ``needs_web_search`` for it. A regex is
    predictable and free; the cost of a false positive is one search credit,
    so the patterns stay narrow.
    """
    return _ASKS_FOR_SEARCH.search(question) is not None


@dataclass(frozen=True)
class ChatReply:
    """The validated answer to one question, ready to format and send.

    ``cited_articles`` are the rows of ``cited_ids`` (story and background),
    in citation order, for the source links. ``background_ids`` are the
    archive articles that were in the prompt, cited or not (for logs/evals).
    ``source`` is where the answer comes from ("articles", "general", "web",
    "mixed"), shown as a label above it; ``needs_web_search`` is the first
    answer's flag (a question only a web search could answer) and
    ``search_query`` the cleaned query (``""`` when not needed).
    ``web_search`` says what happened to the search; ``web_results_used``
    are the web results the final answer validly cited, for the links.
    ``prompt_chars`` and ``model`` describe the call that wrote ``answer``
    (the second one when the web was used). ``llm_calls`` is how many LLM
    calls the answer made (1, or 2 when the second stage ran, even if it
    failed): the bot's usage counters.
    """

    answer: str
    cited_ids: tuple[int, ...]
    cited_articles: tuple[sqlite3.Row, ...]
    used_background: bool
    background_ids: tuple[int, ...]
    prompt_chars: int
    model: str
    source: Source
    needs_web_search: bool
    search_query: str
    web_search: WebSearchStatus = "not-needed"
    web_results_used: tuple[WebResult, ...] = ()
    web_trigger: WebTrigger = "none"
    llm_calls: int = 1

    @property
    def web_search_ran(self) -> bool:
        """A search request was made for this answer (it may have cost a Tavily credit): the per-user counter.

        "used" and "empty" ran; "failed" means the request failed after the
        cap was taken, or the second LLM call failed after a successful
        search (status reset to "failed"): a request was made either way.
        The one "failed" without a request is a search with no query, which
        can't happen from the bot (the fallback query includes the headline).
        "capped", "skipped", "disabled" and "not-needed" made no request.
        """
        return self.web_search in ("used", "empty", "failed")

    @property
    def web_search_unavailable(self) -> bool:
        """The model or the user wanted a web search, and no search produced this answer: a note says so.

        For the "flag" and "asked" triggers: a general-knowledge answer whose
        verification search couldn't run is still a complete answer (and
        labelled as general knowledge), so it gets no note. For "asked", a
        deployment with no search configured ("disabled") gets no note
        either: it would nag on every such question; "capped" and
        "skipped" still get it.
        """
        if self.web_search == "used":
            return False
        if self.needs_web_search:
            return True
        return self.web_trigger == "asked" and self.web_search != "disabled"

    @property
    def web_search_found_nothing(self) -> bool:
        """The model or the user asked for a search, it ran, and the answer used none of it: a note says it was tried.

        Only for the "flag" and "asked" triggers: after a general-knowledge search, an
        answer that cites no web result is simply the first answer confirmed
        (or the articles sufficed), nothing the user needs to be told.
        """
        return self.web_trigger in ("flag", "asked") and self.web_search == "used" and not self.web_results_used


def reconcile_source(
    source: Source,
    cited_ids: Sequence[int],
    *,
    web_cited: Sequence[int] = (),
    story_id: int | None = None,
) -> Source:
    """``source`` corrected against the (validated) citations.

    Citations are the more concrete signal (they name actual articles and
    web results, and become the links under the answer), so they win:

    * any valid web citation: "mixed" with article citations, else "web"
      (whatever the model said);
    * "web" without a valid web citation can't be right: it becomes
      "general", then the next rule applies;
    * "general" with article citations is a contradiction: "mixed".

    "articles" with no valid citation is kept (an answer like "the articles
    don't say" is still about the articles, and the model may just have left
    cited_ids empty); it's only logged, since guessing "general" there could
    mislabel it.
    """
    if web_cited:
        return "mixed" if cited_ids else "web"
    if source == "web":
        source = "general"
    if source == "general" and cited_ids:
        return "mixed"
    if source == "articles" and not cited_ids:
        logger.debug("story %s: source=articles but no valid cited ids, keeping it", story_id)
    return source


def select_story_articles(
    rows: Sequence[sqlite3.Row],
    cited_ids: Sequence[int],
    limit: int = config.CHAT_MAX_STORY_ARTICLES,
) -> list[sqlite3.Row]:
    """At most ``limit`` of the story's article rows: cited first, one per outlet first.

    Same idea as the digest's ``prompt_articles`` (one article per source
    before any second one, newest first), with the articles the digest cited
    ahead of the rest: the story's summary was written from them, so the
    user's question is most likely about what they say. Returned in priority
    order (cited, then the others), which is also the order in the prompt.
    """
    cited = set(cited_ids)

    def newest_first(group: list[sqlite3.Row]) -> list[sqlite3.Row]:
        return sorted(group, key=lambda r: (r["published_at"], r["id"]), reverse=True)

    ordered = newest_first([r for r in rows if r["id"] in cited]) + newest_first(
        [r for r in rows if r["id"] not in cited]
    )
    chosen: dict[int, sqlite3.Row] = {}
    seen_sources: set[str] = set()
    for row in ordered:  # pass 1: one per source
        if len(chosen) < limit and row["source"] not in seen_sources:
            seen_sources.add(row["source"])
            chosen[row["id"]] = row
    for row in ordered:  # pass 2: fill up the remaining slots
        if len(chosen) >= limit:
            break
        chosen.setdefault(row["id"], row)
    return [row for row in ordered if row["id"] in chosen]


def find_background(
    conn: sqlite3.Connection,
    qdrant: QdrantClient,
    sent: db.SentStory,
    question: str,
    *,
    now: datetime,
    limit: int = config.CHAT_BACKGROUND_ARTICLES,
    min_similarity: float | None = config.CHAT_BACKGROUND_MIN_SIMILARITY,
) -> list[sqlite3.Row]:
    """Archive articles related to the question (same topic, recent, not in the story); [] on failure.

    ``min_similarity`` is the dense relevance floor (see ``hybrid_search``):
    with nothing related in the archive, no background beats four unrelated
    articles that cost prompt space and invite the model to drift.
    Any search error (Qdrant, the embedding model) is logged and gives no
    background: the story's own articles are enough to answer most questions.
    """
    if limit <= 0:
        return []
    query = f"{sent.story.headline}\n{question}"
    since = now - timedelta(days=config.ARTICLE_RETENTION_DAYS)
    try:
        hits = hybrid_search(
            qdrant,
            query,
            topic=sent.topic,
            since=since,
            exclude_ids=sent.story.article_ids,
            limit=limit,
            mode="hybrid",
            dense_score_threshold=min_similarity,
        )
    except Exception:
        logger.exception("story %s: background search failed, answering without background", sent.story.id)
        return []
    # get_articles keeps the ranking and skips ids pruned from SQLite
    return db.get_articles(conn, [hit.id for hit in hits])


@dataclass(frozen=True)
class _Checked:
    """One LLM answer after validation against what its prompt contained."""

    answer: str
    cited: tuple[int, ...]
    web_cited: tuple[int, ...]


def _check_answer(
    result: ChatAnswer, provided: dict, web_results: Sequence[WebResult], *, story_id: int
) -> _Checked:
    """Truncate the answer and keep only citations of what the prompt contained (logs the rest).

    Returns an empty ``answer`` when the model wrote none; the caller decides
    what that means (an error for the first call, "keep the first answer" for
    the second).
    """
    answer = truncate(result.answer, config.CHAT_MAX_ANSWER_CHARS)
    cited = tuple(dict.fromkeys(i for i in result.cited_ids if i in provided))
    dropped = [i for i in result.cited_ids if i not in provided]
    if dropped:
        logger.warning("story %s: dropped cited ids not in the prompt: %s", story_id, dropped)
    in_range = range(1, len(web_results) + 1)
    web_cited = tuple(dict.fromkeys(n for n in result.web_cited if n in in_range))
    dropped_web = [n for n in result.web_cited if n not in in_range]
    if dropped_web and web_results:  # without web results the field is meaningless: ignored quietly
        logger.warning("story %s: dropped web citations not in the prompt: %s", story_id, dropped_web)
    return _Checked(answer=answer, cited=cited, web_cited=web_cited)


def fallback_query(headline: str, question: str) -> str:
    """The search query when the model wrote none: the question, with the headline first if it's short.

    A short question ("what score did it get?", "who is he?") has no topic
    words of its own, and the headline always does, so it goes first; a
    longer question is usually self-contained and the headline would only
    dilute it. Short = under 8 words or under 60 characters.
    """
    question = question.strip()
    if len(question.split()) < 8 or len(question) < 60:
        return f"{headline.strip()} {question}".strip()
    return question


def search_for_answer(
    web_search: WebSearch | None,
    web_cap: DailyCap | None,
    query: str,
    *,
    now: datetime,
    story_id: int,
    general: bool = False,
) -> tuple[WebSearchStatus, list[WebResult]]:
    """Run the web search if allowed: ``(status, results)``; never raises.

    The cap is taken *before* searching, so a failed request counts too
    (it may have cost a credit). Any error is logged without the query (it's
    model output and may echo the question) and gives "failed"; only
    http(s) results are kept, in case an injected ``web_search`` is laxer
    than ``search_web``. ``general`` marks a search triggered by a
    general-knowledge answer, which has its own, smaller share of the cap.
    """
    if web_search is None:
        return "disabled", []
    if not query:
        logger.warning("story %s: web search needed but there is no query", story_id)
        return "failed", []
    if web_cap is not None and not web_cap.try_acquire(now, general=general):
        limit = web_cap.general_limit if general else web_cap.limit
        logger.warning(
            "story %s: web search skipped: daily cap of %d %ssearches reached",
            story_id, limit, "general-knowledge " if general else "",
        )
        return "capped", []
    try:
        results = [r for r in web_search(query) if is_http_url(r.url)]
    except WebSearchError as exc:
        logger.warning("story %s: web search failed: %s", story_id, exc)
        return "failed", []
    except Exception as exc:  # a bug or an unexpected library error: still answer
        logger.warning("story %s: web search failed (%s)", story_id, type(exc).__name__)
        return "failed", []
    if not results:
        return "empty", []
    return "used", results


def answer_question(
    conn: sqlite3.Connection,
    qdrant: QdrantClient,
    llm: LLMClient,
    *,
    chat_id: int,
    story: db.SentStory,
    question: str,
    now: datetime | None = None,
    web_search: WebSearch | None = None,
    web_cap: DailyCap | None = None,
    allow_web: bool = True,
    search_on_general: bool = config.WEB_SEARCH_ON_GENERAL_KNOWLEDGE,
    skip_after_seconds: float = config.WEB_SEARCH_SKIP_AFTER_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> ChatReply:
    """Answer ``question`` about ``story``: one LLM call, or two with a web search; nothing is saved.

    ``qdrant`` is the shared client (the bot passes its ``LockedQdrant``);
    ``now`` (aware) dates the background window and the daily cap.
    ``web_search`` (None = disabled) and ``web_cap`` (None = no cap) are
    injected, so tests run without network; see the module docstring for
    the two-stage flow. A question that ``asks_for_search`` searches even
    when the model didn't flag it (whatever ``search_on_general``), and
    takes a normal cap slot. ``search_on_general`` also searches when the
    first answer's (reconciled) source is "general" or "mixed", i.e. it
    relies on the model's own knowledge. When the first call alone took more than
    ``skip_after_seconds`` (``clock``, injectable for tests), there is no
    search and no second call (status "skipped"). ``allow_web=False`` (the
    chat's own daily searches are used up) behaves like the global cap: no
    search, status "capped", and the global ``web_cap`` isn't touched.

    Raises:
        LLMError: the first call failed or its answer was empty (a failing
            second call only falls back to the first answer).
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (e.g. datetime.now(timezone.utc))")
    question = question.strip()
    story_id = story.story.id

    cluster_rows = db.get_articles(conn, story.story.article_ids)
    if not cluster_rows:
        logger.warning("story %s: none of its articles are left in SQLite, answering from the summary", story_id)
    story_rows = select_story_articles(cluster_rows, story.story.cited_ids)
    background = find_background(conn, qdrant, story, question, now=now)
    history = db.get_chat_turns(conn, chat_id, story_id, config.CHAT_HISTORY_TURNS)
    provided = {row["id"]: row for row in [*story_rows, *background]}

    def prompt_for(web_results: Sequence[WebResult] = ()) -> str:
        return build_chat_prompt(
            story.story, story_rows, background, history, question,
            story_date=story.digest_created_at, web_results=web_results,
        )

    # stage 1: articles, background and general knowledge only
    started = clock()
    prompt = prompt_for()
    first = llm.generate(prompt, ChatAnswer, system=CHAT_SYSTEM)
    first_model = getattr(llm, "last_model", None) or "unknown"
    checked = _check_answer(first, provided, (), story_id=story_id)
    if not checked.answer:
        raise LLMError(f"story {story_id}: the LLM returned an empty answer")
    final, final_prompt, final_model = first, prompt, first_model

    first_source = reconcile_source(first.source, checked.cited, story_id=story_id)
    trigger: WebTrigger = "none"
    if first.needs_web_search:
        trigger = "flag"
    elif asks_for_search(question):
        trigger = "asked"
    elif search_on_general and first_source in ("general", "mixed"):
        trigger = "general"
    search_query = (
        clean_query(first.search_query, fallback_query(story.story.headline, question)) if trigger != "none" else ""
    )
    status: WebSearchStatus = "not-needed"
    results: list[WebResult] = []
    web_model = "-"
    llm_calls = 1
    if trigger != "none":
        stage1_seconds = clock() - started
        if stage1_seconds > skip_after_seconds:
            logger.warning(
                "story %s: web search skipped: the first answer took %.0f s (limit %g s)",
                story_id, stage1_seconds, skip_after_seconds,
            )
            status = "skipped"
        elif not allow_web and web_search is not None:
            logger.info("story %s: web search skipped: this chat's daily web searches are used up", story_id)
            status = "capped"
        else:
            status, results = search_for_answer(
                web_search, web_cap, search_query, now=now, story_id=story_id, general=trigger == "general"
            )

    # stage 2: the same context plus the web results; its needs_web_search is ignored
    # Anything going wrong here (LLM, prompt building, validation, a bug) keeps
    # the first answer: the user must never lose an answer to the extra step.
    if status == "used":
        llm_calls = 2  # counted even if it fails: the request may have reached the model
        try:
            web_prompt = prompt_for(results)
            second = llm.generate(web_prompt, ChatAnswer, system=CHAT_SYSTEM)
            web_model = getattr(llm, "last_model", None) or "unknown"
            second_checked = _check_answer(second, provided, results, story_id=story_id)
            if not second_checked.answer:
                raise LLMError("empty answer")
        except Exception as exc:
            # only our own LLMError messages are known to be safe to log (no question, query or key)
            detail = f": {exc}" if isinstance(exc, LLMError) else ""
            logger.warning(
                "story %s: answer with web results failed (%s%s), keeping the first answer",
                story_id, type(exc).__name__, detail,
            )
            status, results, web_model = "failed", [], "-"
        else:
            final, final_prompt, final_model, checked = second, web_prompt, web_model, second_checked

    cited = checked.cited
    background_ids = tuple(row["id"] for row in background)
    # trust the citations over the model's own flag: it may forget to set it
    used_background = bool(set(cited) & set(background_ids)) or (final.used_background and bool(background))
    source = reconcile_source(final.source, cited, web_cited=checked.web_cited, story_id=story_id)
    web_used = tuple(results[n - 1] for n in checked.web_cited) if results else ()

    logger.info(
        "story %s: answered (model=%s, prompt %d chars, %d story + %d background articles, %d history turns, "
        "cited %s, source=%s, needs_web_search=%s, web_trigger=%s, web_search=%s, %d web results, web cited %s, web_model=%s)",
        story_id, first_model, len(final_prompt), len(story_rows), len(background), len(history), list(cited),
        source, first.needs_web_search, trigger, status, len(results), list(checked.web_cited), web_model,
    )
    return ChatReply(
        answer=checked.answer,
        cited_ids=cited,
        cited_articles=tuple(provided[i] for i in cited),
        used_background=used_background,
        background_ids=background_ids,
        prompt_chars=len(final_prompt),
        model=final_model,
        source=source,
        needs_web_search=first.needs_web_search,
        search_query=search_query,
        web_search=status,
        web_results_used=web_used,
        web_trigger=trigger,
        llm_calls=llm_calls,
    )
