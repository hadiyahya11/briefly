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
STORIES_PER_TOPIC = 5
ARTICLE_RETENTION_DAYS = 10

# LLM (Gemini). Model availability on the free tier changes often: on 2026-12-08
# gemini-3.5-flash answered, the others returned 503 (high demand) at times, and
# gemini-2.5-flash was 404 for new keys. Fallbacks are tried in order once the
# primary model is still overloaded/rate-limited after its retries.
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-flash-latest")
LLM_MAX_RETRIES = 4  # retries per model on 429/5xx (so up to 5 attempts each)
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
DIGEST_TIMEZONE = "Europe/Paris"  # when the daily digest is sent, and what "today" means for /digest

# Telegram bot (M4)
DIGEST_SEND_TIME = "08:00"  # HH:MM, local time in DIGEST_TIMEZONE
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

# secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_CHAT_IDS = {int(x) for x in os.getenv("ALLOWED_CHAT_IDS", "").split(",") if x.strip()}
