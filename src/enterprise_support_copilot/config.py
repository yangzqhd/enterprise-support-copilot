"""Settings, read from environment variables (and `.env` at the repo root). Defaults match the evaluated config."""
import os
from pathlib import Path

from dotenv import load_dotenv


def _default_root() -> Path:
    repo = Path(__file__).resolve().parents[2]          # src/enterprise_support_copilot/config.py -> repo root
    return repo if (repo / "prompts").exists() else Path.cwd()


APP_ROOT = Path(os.getenv("APP_ROOT", _default_root()))
load_dotenv(APP_ROOT / ".env")

PROMPTS_DIR = APP_ROOT / "prompts"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", APP_ROOT / "data" / "chroma_db"))
COLLECTION = os.getenv("COLLECTION", "kb_bge_small_c300_title_w_start_index")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gemini-3.1-flash-lite")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite")

K = int(os.getenv("TOP_K", 5))
BEFORE, AFTER = 1, 1                  # neighbor expansion around each hit
MAX_CONTEXT_CHARS = 3000
