"""Chargement des données inventées du dossier `data/`."""
import json

import pandas as pd

from .config import DATA_DIR


def load_agents() -> list[dict]:
    return json.loads((DATA_DIR / "agents.json").read_text(encoding="utf-8"))


def load_profiles() -> list[dict]:
    return json.loads((DATA_DIR / "profiles.json").read_text(encoding="utf-8"))


def load_usage() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "usage.csv", parse_dates=["date"], keep_default_na=False)
    return df


def agent_card(agent: dict) -> str:
    """Description textuelle complète d'un agent, utilisée dans les prompts."""
    tools = ", ".join(agent["tools"]) or "aucun"
    sources = ", ".join(agent["knowledge_sources"]) or "aucune"
    return (
        f"Nom : {agent['name']}\n"
        f"Description : {agent['description']}\n"
        f"Outils : {tools}\n"
        f"Sources de connaissances : {sources}\n"
        f"Instructions système :\n{agent['instructions']}"
    )
