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
STORIES_PER_TOPIC = 5
ARTICLE_RETENTION_DAYS = 10

# secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_CHAT_IDS = {int(x) for x in os.getenv("ALLOWED_CHAT_IDS", "").split(",") if x.strip()}
