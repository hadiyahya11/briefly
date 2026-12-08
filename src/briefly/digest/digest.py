"""Daily digest: turn each topic's top story clusters into summaries with one LLM call.

Pipeline for one topic (``build_topic_digest``):

1. ``cluster_topic`` groups the recent articles into ranked stories,
2. the top ``stories`` clusters are kept and their full articles loaded,
3. **one** structured LLM call writes every story of the topic,
4. the answer is checked against the clusters (see ``align_stories``),
5. ``save_digest`` stores it so the bot can send it and, later, map a reply
   to a Telegram message back to its story's articles.

Why one call per topic rather than one per story:

* **Rate limits and cost.** Gemini's free tier allows a handful of requests
  per minute; 3 topics x 5 stories would be 15 calls a day against 3. Tokens
  are about the same either way (the articles have to be sent anyway), but the
  shared system instruction is only paid once per topic.
* **Consistent style.** The model sees all the stories together, so headline
  length and tone match across the digest, and it won't repeat the same
  background in two stories.
* The cost: one failed call loses the whole topic, so failures are per topic
  (``run_digests`` logs and skips) and the client retries hard before giving up.

How answers are mapped back to clusters: the prompt numbers the stories and
each answer echoes its block number (``story_n``). Matching on cited ids alone
would be fragile (the model can cite nothing, or the wrong story's ids), and
position alone breaks when the model skips or merges a story; so ``story_n``
comes first, and position plus cited-id overlap is only the fallback (see
``match_answers``). The cited ids are then *validated* against the cluster.
"""
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from qdrant_client import QdrantClient

from briefly import config, db
from briefly.cluster import Cluster, cluster_topic
from briefly.llm.client import FakeLLM, LLMClient, LLMError
from briefly.llm.prompts import DIGEST_SYSTEM, build_digest_prompt
from briefly.llm.schemas import StorySummary, TopicDigest
from briefly.sources import Topic

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DigestStory:
    """One validated story: the LLM's text plus the cluster it was written from.

    ``cited_ids`` is never empty and always a subset of ``cluster.article_ids``.
    """

    rank: int
    cluster: Cluster
    headline: str
    summary: str
    agreements: tuple[str, ...]
    differences: tuple[str, ...]
    cited_ids: tuple[int, ...]


@dataclass(frozen=True)
class Digest:
    """A topic's digest, ready to be saved or sent. ``created_at`` is aware UTC."""

    topic: str
    created_at: datetime
    model: str
    stories: tuple[DigestStory, ...]
    prompt_chars: int = 0


StoryInput = tuple[Cluster, list[sqlite3.Row]]


def select_stories(
    conn: sqlite3.Connection,
    client_qdrant: QdrantClient,
    topic: str,
    *,
    now: datetime,
    stories: int = config.STORIES_PER_TOPIC,
) -> list[StoryInput]:
    """The top ``stories`` clusters of ``topic`` with their article rows, in rank order.

    Clusters are rebuilt from the rows actually found in SQLite: an article
    pruned between indexing and now is dropped from its cluster (so saving
    can't link a missing id and trip the foreign key), and a cluster with no
    article left is skipped rather than sent as an empty block.
    """
    selected = []
    for cluster in cluster_topic(conn, client_qdrant, topic, now=now)[:stories]:
        rows = db.get_articles(conn, cluster.article_ids)
        if not rows:
            logger.warning("%s: cluster %s has no articles in SQLite, skipped", topic, cluster.article_ids)
            continue
        if len(rows) < cluster.size:
            found = {row["id"] for row in rows}
            logger.warning(
                "%s: articles %s of a cluster are missing from SQLite, left out",
                topic, [i for i in cluster.article_ids if i not in found],
            )
            cluster = replace(
                cluster,
                article_ids=tuple(row["id"] for row in rows),  # get_articles keeps cluster order
                sources=frozenset(row["source"] for row in rows),
                latest=max(datetime.fromisoformat(row["published_at"]) for row in rows),
            )
        selected.append((cluster, rows))
    return selected


def prompt_articles(
    rows: Sequence[sqlite3.Row], limit: int = config.DIGEST_MAX_ARTICLES_PER_STORY
) -> list[sqlite3.Row]:
    """At most ``limit`` of a story's articles for the prompt, in their original order.

    Picks one article per source first (each source's most recent; sources
    with fresher coverage first), so the agree/differ comparison sees every
    outlet, then fills the remaining slots with the most recent articles.
    Only the prompt is capped: the saved story keeps the whole cluster.
    """
    if len(rows) <= limit:
        return list(rows)
    newest_first = sorted(rows, key=lambda r: (r["published_at"], r["id"]), reverse=True)
    chosen: dict[int, sqlite3.Row] = {}
    seen_sources: set[str] = set()
    for row in newest_first:
        if len(chosen) < limit and row["source"] not in seen_sources:
            seen_sources.add(row["source"])
            chosen[row["id"]] = row
    for row in newest_first:
        if len(chosen) >= limit:
            break
        chosen.setdefault(row["id"], row)
    return [row for row in rows if row["id"] in chosen]


def _clean_list(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(s.strip() for s in items if s and s.strip())


def match_answers(
    topic: str, clusters: Sequence[Cluster], answers: Sequence[StorySummary]
) -> list[tuple[int, StorySummary]]:
    """``(cluster index, answer)`` pairs, sorted by cluster index; unmatched answers are dropped.

    Pure position matching silently mis-assigns stories when the model skips
    or merges one in the middle ([A, B, C] -> [A', C'] would save C' under B).
    So:

    1. an answer whose ``story_n`` is in range, unique among the answers and
       not contradicted by its citations is matched to that block.
       "Contradicted" means it cites none of that block's ids but some of
       another block's (the model numbered it wrong, e.g. after skipping one);
    2. the others go to the still-unmatched cluster whose ids they cite the
       most, preferring their own position on a tie;
    3. an answer left over that cites nothing usable takes its own position's
       cluster if that one is still free (``story_n`` is required, so this is
       rare), otherwise it's dropped.

    Answers with citations are placed before citation-less ones, so a vague
    answer can't take the cluster a well-cited one belongs to. Every re-map
    and drop is logged.
    """
    n = len(clusters)
    ids = [set(c.article_ids) for c in clusters]
    counts = Counter(a.story_n for a in answers)
    matched: dict[int, StorySummary] = {}
    fallback: list[tuple[int, StorySummary]] = []
    for pos, answer in enumerate(answers):
        k = answer.story_n
        cited = set(answer.source_ids)
        valid = k is not None and 1 <= k <= n and counts[k] == 1
        contradicted = (
            valid and cited and not cited & ids[k - 1]
            and any(cited & ids[i] for i in range(n) if i != k - 1)
        )
        if valid and not contradicted:
            matched[k - 1] = answer
            continue
        if contradicted:
            logger.warning(
                "%s: answer %d says story_n=%d but cites only other stories' ids; matching by citations",
                topic, pos + 1, k,
            )
        fallback.append((pos, answer))

    leftover: list[tuple[int, StorySummary]] = []
    for pos, answer in fallback:
        cited = set(answer.source_ids)
        free = [i for i in range(n) if i not in matched]
        best = max(free, key=lambda i: (len(cited & ids[i]), i == pos, -i), default=None)
        if best is None or not cited & ids[best]:
            leftover.append((pos, answer))
            continue
        logger.warning(
            "%s: answer %d (story_n=%s) matched to story %d by cited ids%s",
            topic, pos + 1, answer.story_n, best + 1, "" if best == pos else " (re-mapped from its position)",
        )
        matched[best] = answer

    for pos, answer in leftover:
        if pos < n and pos not in matched:
            logger.warning(
                "%s: answer %d (story_n=%s) cites no matching id, matched to story %d by position",
                topic, pos + 1, answer.story_n, pos + 1,
            )
            matched[pos] = answer
        else:
            logger.warning(
                "%s: answer %d (story_n=%s) matches no free story, dropped", topic, pos + 1, answer.story_n
            )

    missing = [i + 1 for i in range(n) if i not in matched]
    if missing or len(answers) != n:
        logger.warning(
            "%s: LLM returned %d answers for %d stories; stories without an answer: %s",
            topic, len(answers), n, missing or "none",
        )
    return sorted(matched.items())


def align_stories(topic: str, clusters: Sequence[Cluster], answers: Sequence[StorySummary]) -> list[DigestStory]:
    """Match the LLM's answers to the clusters (``match_answers``) and enforce the rules it was given.

    * Stories without an answer are dropped; ranks stay consecutive (1..k) in
      cluster order.
    * Cited ids not in that story's cluster are dropped (a hallucinated id, or
      one from another story); if none is left, the whole cluster is cited.
      Any id of the cluster is accepted, not only those shown in the prompt.
    * Single-source stories get empty agreements/differences even if the
      model filled them: with one outlet there is nothing to compare.
    """
    aligned = []
    for rank, (index, answer) in enumerate(match_answers(topic, clusters, answers), start=1):
        cluster = clusters[index]
        allowed = set(cluster.article_ids)
        cited = tuple(dict.fromkeys(i for i in answer.source_ids if i in allowed))
        foreign = [i for i in answer.source_ids if i not in allowed]
        if foreign:
            logger.warning("%s story %d: dropped cited ids not in its cluster: %s", topic, index + 1, foreign)
        if not cited:
            logger.warning("%s story %d: no valid cited id, citing the whole cluster", topic, index + 1)
            cited = cluster.article_ids
        agreements, differences = _clean_list(answer.agreements), _clean_list(answer.differences)
        if cluster.n_sources < 2 and (agreements or differences):
            logger.debug("%s story %d: single source, agreements/differences cleared", topic, index + 1)
            agreements, differences = (), ()
        aligned.append(
            DigestStory(
                rank=rank,
                cluster=cluster,
                headline=answer.headline.strip(),
                summary=answer.summary.strip(),
                agreements=agreements,
                differences=differences,
                cited_ids=cited,
            )
        )
    return aligned


def build_topic_digest(
    conn: sqlite3.Connection,
    client_qdrant: QdrantClient,
    llm: LLMClient,
    topic: str,
    *,
    label: str | None = None,
    now: datetime | None = None,
    stories: int = config.STORIES_PER_TOPIC,
) -> Digest | None:
    """Write the digest of ``topic`` with exactly one LLM call; None if there's nothing to write.

    ``label`` is the display name used in the prompt (defaults to the key).
    Nothing is saved here (see ``save_digest``).

    Raises:
        LLMError: the call failed, or it returned no usable story.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (e.g. datetime.now(timezone.utc))")

    selected = select_stories(conn, client_qdrant, topic, now=now, stories=stories)
    if not selected:
        logger.info("%s: no clusters in the window, no digest (no LLM call)", topic)
        return None

    prompt = build_digest_prompt(label or topic, [prompt_articles(rows) for _, rows in selected])
    answer = llm.generate(prompt, TopicDigest, system=DIGEST_SYSTEM)
    aligned = align_stories(topic, [cluster for cluster, _ in selected], answer.stories)
    if not aligned:
        raise LLMError(f"{topic}: the LLM returned no stories")

    model = llm.last_model or "unknown"
    logger.info(
        "%s: digest of %d stories from 1 LLM call (model=%s, prompt %d chars)",
        topic, len(aligned), model, len(prompt),
    )
    return Digest(topic=topic, created_at=now, model=model, stories=tuple(aligned), prompt_chars=len(prompt))


def save_digest(conn: sqlite3.Connection, digest: Digest) -> int:
    """Store ``digest`` and return its id. **Commits**, in one transaction.

    Unlike the low-level ``db`` helpers, this owns its transaction: a digest is
    only useful whole (the bot sends all its stories), so the header, stories
    and article links are written together or not at all.
    """
    with conn:
        digest_id = db.insert_digest(conn, topic=digest.topic, created_at=digest.created_at, model=digest.model)
        for story in digest.stories:
            db.insert_digest_story(
                conn,
                digest_id=digest_id,
                rank=story.rank,
                headline=story.headline,
                summary=story.summary,
                agreements=story.agreements,
                differences=story.differences,
                article_ids=story.cluster.article_ids,
                cited_ids=story.cited_ids,
            )
    return digest_id


def run_digests(
    conn: sqlite3.Connection,
    client_qdrant: QdrantClient,
    llm: LLMClient,
    topics: Sequence[Topic],
    *,
    now: datetime | None = None,
    stories: int = config.STORIES_PER_TOPIC,
    save: bool = True,
) -> tuple[list[tuple[Digest, int | None]], Counter]:
    """Build (and by default save) the digest of every topic; one failing topic doesn't stop the rest.

    Returns ``([(digest, digest_id or None if not saved), ...], stats)`` with
    stats keys ``ok``, ``empty`` (no clusters, no call) and ``failed``. All
    topics share one ``now`` so they cover the same window.
    """
    now = now or datetime.now(timezone.utc)
    results: list[tuple[Digest, int | None]] = []
    stats: Counter = Counter()
    for topic in topics:
        try:
            digest = build_topic_digest(
                conn, client_qdrant, llm, topic.key, label=topic.label, now=now, stories=stories
            )
            if digest is None:
                stats["empty"] += 1
                continue
            digest_id = save_digest(conn, digest) if save else None
        except LLMError as exc:
            logger.error("%s: digest failed, skipped: %s", topic.key, exc)
            stats["failed"] += 1
            continue
        except Exception:  # a bug or an I/O error in one topic must not cost the others
            logger.exception("%s: unexpected error, digest skipped", topic.key)
            stats["failed"] += 1
            continue
        results.append((digest, digest_id))
        stats["ok"] += 1
    return results, stats


# --- offline demo ---------------------------------------------------------

_STORY_RE = re.compile(r'<story n="(\d+)" sources="(\d+)" article_ids="([\d, ]*)">(.*?)</story>', re.DOTALL)
_TITLE_RE = re.compile(r"^Title: (.*)$", re.MULTILINE)


def echo_digest(prompt: str, schema: type, system: str) -> TopicDigest:
    """A deterministic fake answer built from the prompt itself (for ``--fake`` demos).

    Each story's headline is its first article's title and it cites every
    article, so the whole pipeline (prompt, alignment, saving, printing) can
    run offline with no API key.
    """
    stories = []
    for n, n_sources, ids, body in _STORY_RE.findall(prompt):
        title = _TITLE_RE.search(body)
        article_ids = [int(i) for i in ids.replace(" ", "").split(",") if i]
        multi = int(n_sources) >= 2
        stories.append(
            StorySummary(
                story_n=int(n),
                headline=title.group(1) if title else "(untitled)",
                summary=f"Offline demo: {len(article_ids)} article(s) from {n_sources} source(s); no LLM was called.",
                agreements=["(fake) the sources cover the same event"] if multi else [],
                differences=[],
                source_ids=article_ids,
            )
        )
    return TopicDigest(stories=stories)


def fake_digest_llm() -> FakeLLM:
    """A ``FakeLLM`` that answers digest prompts with ``echo_digest``."""
    return FakeLLM(echo_digest, model="fake-echo")
