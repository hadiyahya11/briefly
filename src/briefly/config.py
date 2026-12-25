"""Central configuration: paths, models, tunables and secrets loaded from .env."""
import os
from pathlib import Path

from dotenv import load_dotenv #copies the environment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# paths
PACKAGE_DIR = Path(__file__).resolve().parent
SOURCES_FILE = PACKAGE_DIR / "sources.yaml"  # topics -> RSS feeds
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "briefly.sqlite"
QDRANT_PATH = DATA_DIR / "qdrant_storage"

MODELS_DIR = DATA_DIR / "models"  # FastEmbed model cache (the default temp folder gets cleared)
EMBED_LEAD_CHARS = 500  # how much of an article's text is embedded with its title (the lead)

# vector store
COLLECTION = "articles"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_DIM = 384
SPARSE_MODEL = "Qdrant/bm25"

# pipeline tunables
INGEST_EVERY_HOURS = 4
CLUSTER_WINDOW_HOURS = 36
# Cosine distance under which (average linkage) articles count as the same story.
# Chosen by the M3 eval (python -m briefly.eval report, 2026-12-09): 120 stratified
# pairs labelled by Gemini, 20 checked by hand (85% agreement). 0.19 maximises
# F0.5 (P 0.92, R 0.65); F1 peaks at 0.23, and precision collapses above ~0.24.
# F0.5 because a wrong merge corrupts a summary while a missed one only drops a
# source. One day of data and 34 positive pairs: re-run the eval as data grows.
CLUSTER_DISTANCE_THRESHOLD = 0.19
# Stories per topic in a built digest (one LLM call ranks and summarizes them).
STORIES_PER_TOPIC = 5
# The per-user choices of /stories (NULL in users.stories = STORIES_PER_TOPIC).
# Delivery only trims a built digest (its first N stories are the best ranked),
# so the largest choice must be STORIES_PER_TOPIC: a larger one couldn't be
# served without building more stories.
STORIES_CHOICES = (3, STORIES_PER_TOPIC)
ARTICLE_RETENTION_DAYS = 10

# LLM (Gemini). Model availability on the free tier changes often: on 2026-12-08
# gemini-3.5-flash answered, the others returned 503 (high demand) at times, and
# gemini-2.5-flash was 404 for new keys. Fallbacks are tried in order once the
# primary model is still overloaded/rate-limited after its retries.
GEMINI_MODEL = "gemini-3.5-flash"
# Availability over quality: on 2026-12-14 both 3.5-flash and 3.8-flash
# returned 503 for minutes while 3.5-flash-lite answered in about 1 s. The lite
# model writes slightly plainer summaries and follows long instructions less
# reliably, but a digest or an answer that arrives beats a better one that
# doesn't; the outputs are schema-constrained and the cited ids are validated
# either way. The model used is stored with each digest and logged per answer.
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest")
# Retries per model on 429/5xx (so up to 3 attempts each, ~2 + 4 s of backoff
# plus the requests: ~15 s on a busy model before moving on). Overload tends to
# last minutes, so switching model early helps more than waiting longer.
LLM_MAX_RETRIES = 2
# None = don't send the parameter, keep the model's default (1.0). Google's
# guidance for Gemini 3.x is to leave temperature at its default: lower values
# can cause looping or degraded output with these reasoning models.
# Faithfulness comes from the prompt and the schema, not from temperature.
LLM_TEMPERATURE: float | None = None
# Summarising given articles needs little reasoning. With the model's default
# thinking, one science digest took 183 s (2.4k thinking tokens for 0.8k of
# output) on 2026-12-08. None = the model's default.
LLM_THINKING_LEVEL: str | None = "low"
LLM_TIMEOUT_SECONDS = 120  # per HTTP request; the SDK default is no timeout at all
# Budget for one generate() call across all retries and fallback models, checked
# before each attempt and each sleep (so the worst case is about this plus one
# request timeout). Keeps a scheduled digest from hanging for many minutes.
LLM_MAX_TOTAL_SECONDS = 300
DIGEST_ARTICLE_CHARS = 3000  # per-article text budget in the digest prompt
# Articles of one story sent to the LLM (one per source first, then the most
# recent): bounds the prompt when a big story has many near-identical pieces.
DIGEST_MAX_ARTICLES_PER_STORY = 6
# The server's day: a digest is built once per topic and *Paris* day, and
# shared by every user whatever their timezone (see DIGEST_EARLIEST_BUILD_TIME).
# Also the default timezone of a user who never set one (/timezone).
DIGEST_TIMEZONE = "Europe/Paris"

# Telegram bot (M4)
DIGEST_SEND_TIME = "08:00"  # HH:MM: a user's default delivery time, in their timezone (/time)
# Per-user delivery (M6): a job runs every DIGEST_TICK_MINUTES (on the quarter
# hour) and sends the digest to users whose local time has reached their
# digest_time and who haven't had today's (their local day). A time between
# ticks (07:05) is delivered at the next tick (07:15).
DIGEST_TICK_MINUTES = 15
# Before this time (HH:MM in DIGEST_TIMEZONE), a scheduled delivery that finds
# no digest built yet for the server's day sends the previous day's digest
# instead of building today's. Without it, a user in Tokyo (08:00 JST = 00:00
# Paris) would trigger the day's build at midnight, and everyone in Europe
# would get an 8-hour-old digest. Users served before this time (Asia/Pacific
# mornings, very early risers) get the latest digest built, up to ~a day old.
DIGEST_EARLIEST_BUILD_TIME = "05:00"
# A scheduled build that fails (Gemini down) is retried for its recipients at
# the next ticks; after this many failed ticks (~1 hour) they get a one-line
# note pointing to /digest <topic> instead (also at the server's day change).
DIGEST_BUILD_RETRY_TICKS = 4
RUN_INGEST_ON_START = True  # run the first ingest job shortly after start, not INGEST_EVERY_HOURS later
INGEST_FIRST_DELAY_SECONDS = 10  # delay before that first run (lets the bot finish starting up)
TELEGRAM_MAX_MESSAGE_CHARS = 4096  # Telegram's limit per text message (after entity parsing)
TELEGRAM_SEND_INTERVAL_SECONDS = 0.3  # pause between the messages of a burst (simple flood protection)
# A story message is kept well under the limit, so it's never split in practice:
# these caps apply to the plain text (before HTML escaping), with "…" when cut.
STORY_MAX_HEADLINE_CHARS = 200
STORY_MAX_SUMMARY_CHARS = 1800
STORY_MAX_BULLETS = 4  # per "Agree" / "Differ" list
STORY_MAX_BULLET_CHARS = 250
STORY_MAX_SOURCE_LINKS = 6  # one link per outlet, cited articles first

# Reply-to-story chat (M4): one LLM call per question, grounded in the story's
# cluster, a few archive articles found by hybrid search, and recent turns.
CHAT_MAX_STORY_ARTICLES = 8  # cluster articles in the prompt (cited first, one per source first)
CHAT_ARTICLE_CHARS = 4000  # text per story article (more than the digest: one story, detailed questions)
CHAT_BACKGROUND_ARTICLES = 4  # archive articles (same topic, last ARTICLE_RETENTION_DAYS) for background
CHAT_BACKGROUND_CHARS = 1500  # text per background article: context, not the main source
CHAT_HISTORY_TURNS = 6  # previous messages (user + assistant) about this story sent back to the model
# A plain (non-reply) message continues the chat's latest story conversation
# if its last turn is at most this old; otherwise the user gets the "use Reply" hint.
CHAT_FOLLOWUP_WINDOW_MINUTES = 30
CHAT_MAX_QUESTION_CHARS = 1000  # longer questions are refused (prompt size, abuse)
# Questions sent while an answer is being written wait their turn (never
# refused for being fast); only beyond this many waiting (not counting the one
# being answered) is a question refused, to protect the free-tier Gemini quota.
CHAT_MAX_QUEUED_PER_CHAT = 3
CHAT_MAX_ANSWER_CHARS = 2500  # the answer text is cut to this (plain text, before escaping)
# Background floor: minimum dense cosine similarity between the query (headline
# + question, bge query prefix) and an archive article. Without it RRF always
# returns CHAT_BACKGROUND_ARTICLES hits, however unrelated. Calibrated on
# 2026-12-14: on 5 real story questions, clearly related archive articles
# (earlier coverage of the same telescope, the same model) scored 0.69-0.83
# and off-topic ones 0.58-0.67; on the 120 M3 labelled pairs (title as query),
# "far" pairs never passed 0.57, different-story pairs had p95 0.74 and
# same-story pairs median 0.78. 0.70 drops the off-topic hits and keeps
# same-topic background (background needn't be the same story).
CHAT_BACKGROUND_MIN_SIMILARITY = 0.70
# The chat has its own Gemini client: a user is waiting, so it gives up much
# sooner than the digest (one retry per model, a short request timeout, and a
# total budget; the deadline is only checked between requests, so the request
# timeout bounds the overshoot).
# Per-job models (M5): the free tier's daily quota is per model, and on
# 2026-12-14 gemini-3.5-flash stopped answering (429) after about 20 requests
# that day, while Flash-Lite has a much larger daily quota (a third-party
# figure says ~500 RPD; check AI Studio for this key's real limits). The
# digest makes ~3 calls a day and benefits from Flash's better summaries, so
# it keeps GEMINI_MODEL; chat makes many small calls, so it runs on Flash-Lite.
# M6: chat never falls back to GEMINI_MODEL: with strangers chatting, a
# Flash-Lite outage would otherwise move chat onto the digest's model and
# burn its small per-model quota, and the digest is the product. Only
# Flash-Lite models here. Checked live on 2026-12-15: gemini-2.5-flash-lite is
# 404 for new keys, and gemini-flash-lite-latest / gemini-3.1-flash-lite-preview
# resolve to the two models below (same quota), so they add nothing. Checked
# at import time below.
CHAT_GEMINI_MODEL = "gemini-3.5-flash-lite"
CHAT_GEMINI_FALLBACK_MODELS = ("gemini-3.1-flash-lite",)
CHAT_LLM_MAX_RETRIES = 1
CHAT_LLM_TIMEOUT_SECONDS = 20  # leaves room in the 60 s budget for a fallback if the primary hangs
CHAT_LLM_MAX_TOTAL_SECONDS = 60
# Web search for chat (M5): when the first answer says only the web could
# answer (ChatAnswer.needs_web_search), one Tavily search, then a second LLM
# call with the results. Tavily's free plan gives 1,000 credits a month and a
# "basic" search costs 1, so WEB_SEARCH_MAX_PER_DAY (global, all chats) keeps
# a month under ~900. The search query is model output (it can be steered by
# article text), so it is capped and only ever sent to Tavily, never logged.
WEB_SEARCH_MAX_RESULTS = 3
WEB_SEARCH_TIMEOUT_SECONDS = 10
WEB_RESULT_CHARS = 1500  # text per web result in the prompt (Tavily snippets are ~400-1500 chars)
WEB_SEARCH_MAX_QUERY_CHARS = 200
WEB_SEARCH_MAX_PER_DAY = 30  # local day in DIGEST_TIMEZONE; in memory, so a restart resets it
# Also search when the first answer relies on the model's own knowledge
# (source "general" or "mixed"), not only when it flags needs_web_search:
# Flash-Lite rarely flags niche terms it can describe vaguely ("What is
# Terminal-Bench?" got a generic definition, even with a prompt nudge), and
# a web search turns that unverified general knowledge into cited web facts.
# Answers purely from the articles never search; WEB_SEARCH_MAX_PER_DAY bounds the cost.
WEB_SEARCH_ON_GENERAL_KNOWLEDGE = True
# Of the daily searches, the general-knowledge trigger may use at most this
# many, so questions the model says only the web can answer (needs_web_search)
# always keep WEB_SEARCH_MAX_PER_DAY - this slots.
WEB_SEARCH_GENERAL_MAX_PER_DAY = 20
# No search (and no second call) when the first answer alone took longer than
# this: Gemini is slow or retrying, and the user has waited long enough.
# Worst case with a search: just under this, plus the search timeout
# (WEB_SEARCH_TIMEOUT_SECONDS), plus the second call's CHAT_LLM_MAX_TOTAL_SECONDS
# and one request timeout of overshoot (~30 + 10 + 60 + 20 = ~120 s); typical ~3-4 s.
WEB_SEARCH_SKIP_AFTER_SECONDS = 30
# /digest: if a topic is still building after this long, the "Building…" note
# is edited once to say Gemini is busy.
DIGEST_PROGRESS_NOTE_SECONDS = 20

# Users and access (M6). "open": anyone can use the bot in a private chat and
# is registered on first contact, up to MAX_USERS (admins don't count against
# the cap check and always pass). "allowlist": only ALLOWED_CHAT_IDS and the
# admins (the M4 behaviour). Validated by the bot's CLI, so a typo fails at start.
ACCESS_MODES = ("open", "allowlist")
ACCESS_MODE = os.getenv("ACCESS_MODE", "open").strip().lower() or "open"
# Active registered users before new chats get BOT_FULL. Inactive users (they
# blocked the bot) don't count, so their slots free up; one who comes back is
# reactivated even when the bot is full (the slot was theirs).
MAX_USERS = 100
# Topics a user gets until they pick their own (users.topics is NULL), and
# the ones ticked in the picker of a new user. None = every topic in
# sources.yaml (config can't read the catalog: sources.py imports config).
# Kept at the original three when business/world/climate were added
# (2026-12-25): with None, every user who never opened /topics would suddenly
# get twice the messages, and each followed topic is one more daily Flash call
# against its small quota. The new topics are opt-in from /topics.
DEFAULT_TOPICS: tuple[str, ...] | None = ("ai", "science", "sports")
# The access gate runs on every update; it writes a known user's last_seen_at
# at most this often (an in-memory timestamp per chat skips the write otherwise).
USER_SEEN_UPDATE_MINUTES = 10
# Privacy: chat turns (questions and answers) and the story-message map are
# deleted after this many days (once a day, from the ingest job). A reply to
# a story message older than this gets the "not a story" answer.
CHAT_TURN_RETENTION_DAYS = 30
# Privacy policy for the server logs (chat ids and which commands or actions
# were used, never message text), stated by /privacy. Not enforced here: the
# deployment's log rotation (M7, Docker logging options) must keep to it.
LOG_RETENTION_DAYS = 14
# Fair use (M6): the bot runs on free tiers shared by every user (Gemini
# Flash-Lite for chat, ~500 requests a day reported; Tavily, 1,000 searches a
# month), so strangers must not be able to use them up. Counted per *server*
# day (DIGEST_TIMEZONE, midnight Paris), the same day as the web DailyCap and
# the digests: one day for everyone, and changing /timezone can't reset it.
# Stored in SQLite (table usage), so a restart doesn't reset the counts.
# Admins are counted too (for /stats) but never limited.
# A question is counted when its answer starts (stage-1 LLM call), not when
# it's queued: refused or queue-full questions cost nothing. Questions already
# queued when a cap is reached still go through (at most CHAT_MAX_QUEUED_PER_CHAT).
CHAT_QUESTIONS_PER_USER_PER_DAY = 15
# Per user, within the global WEB_SEARCH_MAX_PER_DAY: past it, an answer that
# would search gets the "web search not available" treatment (status "capped").
WEB_SEARCHES_PER_USER_PER_DAY = 3
# Global, all chats together. Counts questions, not LLM calls: each question
# is one call, plus a second one only after a web search, and those are at
# most WEB_SEARCH_MAX_PER_DAY (30). So 300 questions mean at most ~330 logical
# calls, leaving headroom in Flash-Lite's ~500 for retries and fallbacks.
CHAT_QUESTIONS_TOTAL_PER_DAY = 300
# Usage rows (per chat and day) are deleted after this many days, with the chat history.
USAGE_RETENTION_DAYS = 30
# Shown by /timezone as examples (any IANA name is accepted).
TIMEZONE_EXAMPLES = ("Europe/Paris", "Europe/London", "America/New_York", "Asia/Tokyo")

# clustering evaluation (python -m briefly.eval): LLM-labelled article pairs
EVAL_DIR = DATA_DIR / "eval"
EVAL_LABELS_FILE = EVAL_DIR / "labels.jsonl"
# Pair buckets by cosine distance: close < 0.18 <= borderline <= 0.30 < far.
EVAL_BUCKET_EDGES = (0.18, 0.30)
# Pairs sampled per bucket, in total over all topics (split evenly between
# topics, capped by what each window has). Weighted towards borderline: that's
# where the threshold decision lives; far pairs are a sanity check.
EVAL_PAIRS_PER_BUCKET = {"close": 25, "borderline": 70, "far": 25}
EVAL_SEED = 42
EVAL_BATCH_SIZE = 30  # pairs per labelling call (~120 pairs -> 4 calls)
EVAL_LEAD_CHARS = 600  # article text per side of a pair in the labelling prompt
EVAL_REVIEW_LEAD_CHARS = 300  # article text shown per side in the interactive review
EVAL_REVIEW_PAIRS = 20  # pairs the user labels by hand (in total, across sessions)
EVAL_THRESHOLDS = (0.10, 0.35, 0.01)  # sweep: start, stop (inclusive), step



def check_chat_models(digest_model: str, chat_models: tuple[str, ...]) -> None:
    """Raise if the digest's model is one of the chat's models (they must not share a per-model quota).

    Raises:
        ValueError: ``digest_model`` is in ``chat_models``.
    """
    if digest_model in chat_models:
        raise ValueError(
            f"config: GEMINI_MODEL ({digest_model}) must not be a chat model "
            f"(CHAT_GEMINI_MODEL / CHAT_GEMINI_FALLBACK_MODELS): chat would use up the digest's quota"
        )


check_chat_models(GEMINI_MODEL, (CHAT_GEMINI_MODEL, *CHAT_GEMINI_FALLBACK_MODELS))

# secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
# optional: without it the chat never searches the web (logged once at startup)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY") or None


def _chat_ids(value: str | None) -> frozenset[int]:
    """``"1, 2"`` -> ``frozenset({1, 2})``; empty or unset -> empty."""
    return frozenset(int(x) for x in (value or "").split(",") if x.strip())


# allowlist mode only: the chats that may use the bot (admins always may)
ALLOWED_CHAT_IDS = _chat_ids(os.getenv("ALLOWED_CHAT_IDS"))
# Admins: always pass the gate (even when the bot is full) and are flagged in
# the users table (for /stats later). Falls back to ALLOWED_CHAT_IDS, so an
# M4-era .env with only ALLOWED_CHAT_IDS makes the owner admin.
ADMIN_CHAT_IDS = _chat_ids(os.getenv("ADMIN_CHAT_IDS")) or ALLOWED_CHAT_IDS
