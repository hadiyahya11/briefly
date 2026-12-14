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

Then **one** structured LLM call (``ChatAnswer``), and its cited ids are
checked against the ids actually put in the prompt: an id the model invents
(or copies from an article text) is dropped rather than turned into a link.
The answer may use general knowledge for definitions and background (never
for story facts); ``source`` says which, and is sanity-checked against the
citations (``reconcile_source``). ``needs_web_search`` / ``search_query``
flag questions neither the articles nor general knowledge can answer.

``answer_question`` doesn't save anything: the caller records the turns only
once the answer has been delivered, so a failed send leaves no half-turn in
the history.
"""
import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from qdrant_client import QdrantClient

from briefly import config, db
from briefly.bot.format import truncate
from briefly.index.store import hybrid_search
from briefly.llm.client import LLMClient, LLMError
from briefly.llm.prompts import CHAT_SYSTEM, build_chat_prompt
from briefly.llm.schemas import ChatAnswer, Source

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatReply:
    """The validated answer to one question, ready to format and send.

    ``cited_articles`` are the rows of ``cited_ids`` (story and background),
    in citation order, for the source links. ``background_ids`` are the
    archive articles that were in the prompt, cited or not (for logs/evals).
    ``source`` is where the answer comes from ("articles", "general",
    "mixed"), shown as a label above it; ``needs_web_search`` and
    ``search_query`` flag a question only a web search could answer.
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


def reconcile_source(source: Source, cited_ids: Sequence[int], *, story_id: int | None = None) -> Source:
    """``source`` corrected against the (validated) citations.

    "general" with citations is a contradiction, and the citations are the
    more concrete signal (they name actual articles, and they become the
    "Sources:" links under the answer), so it becomes "mixed". "articles" with no
    valid citation is kept (an answer like "the articles don't say" is still
    about the articles, and the model may just have left cited_ids empty);
    it's only logged, since guessing "general" there could mislabel it.
    """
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


def answer_question(
    conn: sqlite3.Connection,
    qdrant: QdrantClient,
    llm: LLMClient,
    *,
    chat_id: int,
    story: db.SentStory,
    question: str,
    now: datetime | None = None,
) -> ChatReply:
    """Answer ``question`` about ``story`` with one LLM call; nothing is saved.

    ``qdrant`` is the shared client (the bot passes its ``LockedQdrant``);
    ``now`` (aware) dates the background window.

    Raises:
        LLMError: the call failed or the answer was empty.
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

    prompt = build_chat_prompt(
        story.story, story_rows, background, history, question, story_date=story.digest_created_at
    )
    result = llm.generate(prompt, ChatAnswer, system=CHAT_SYSTEM)

    answer = truncate(result.answer, config.CHAT_MAX_ANSWER_CHARS)
    if not answer:
        raise LLMError(f"story {story_id}: the LLM returned an empty answer")

    provided = {row["id"]: row for row in [*story_rows, *background]}
    cited = tuple(dict.fromkeys(i for i in result.cited_ids if i in provided))
    dropped = [i for i in result.cited_ids if i not in provided]
    if dropped:
        logger.warning("story %s: dropped cited ids not in the prompt: %s", story_id, dropped)
    background_ids = tuple(row["id"] for row in background)
    # trust the citations over the model's own flag: it may forget to set it
    used_background = bool(set(cited) & set(background_ids)) or (result.used_background and bool(background))

    source = reconcile_source(result.source, cited, story_id=story_id)
    search_query = result.search_query.strip() if result.needs_web_search else ""

    model = getattr(llm, "last_model", None) or "unknown"
    logger.info(
        "story %s: answered (model=%s, prompt %d chars, %d story + %d background articles, %d history turns, "
        "cited %s, source=%s, needs_web_search=%s)",
        story_id, model, len(prompt), len(story_rows), len(background), len(history), list(cited),
        source, result.needs_web_search,
    )
    return ChatReply(
        answer=answer,
        cited_ids=cited,
        cited_articles=tuple(provided[i] for i in cited),
        used_background=used_background,
        background_ids=background_ids,
        prompt_chars=len(prompt),
        model=model,
        source=source,
        needs_web_search=result.needs_web_search,
        search_query=search_query,
    )
