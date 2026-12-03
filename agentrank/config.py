"""Chemins, modèles et clé d'API (lue dans `.env`, jamais dans le code)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EVALUATION_FILE = RESULTS_DIR / "evaluation.json"
CACHE_FILE = RESULTS_DIR / "llm_cache.jsonl"

load_dotenv(ROOT / ".env")

AGENT_MODEL = os.getenv("AGENT_MODEL", "mistral-small-latest")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "mistral-large-latest")
EMBED_MODEL = "mistral-embed"


def api_key() -> str | None:
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    return key or None
