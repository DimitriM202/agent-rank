"""Mode hors-ligne : heuristiques simples quand il n'y a ni clé Mistral ni cache.

Elles produisent exactement la même structure que l'évaluation Mistral, pour
que le tableau de bord fonctionne toujours. Elles sont volontairement simples
(mots communs, qualité apparente des instructions) et signalées à l'écran.
"""
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime

from .data import load_agents, load_profiles

STOPWORDS = {
    "avec", "dans", "pour", "les", "des", "une", "sur", "par", "aux", "est", "son", "ses",
    "leur", "leurs", "cette", "tout", "tous", "plus", "sans", "elle", "fait", "faire",
    "partir", "donne", "donnee", "utilisateur", "chaque", "selon", "comme", "entre",
    "client", "clients", "equipe", "projet", "travail", "apres", "afin", "quand", "aussi",
    # verbes trop génériques pour distinguer les tâches
    "preparer", "prepare", "rediger", "redige", "ecrire", "ecrit", "construire", "mettre",
    "tenir", "suivre", "jour",
}
OFFLINE_SIM_THRESHOLD = 0.35


def tokens(text: str) -> list[str]:
    """Mots normalisés : minuscules, sans accents, sans pluriel, tronqués à 6 lettres."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    words = re.findall(r"[a-z]+", text)
    out = []
    for w in words:
        if len(w) < 4 or w in STOPWORDS:
            continue
        w = w[:-1] if w.endswith("s") else w
        out.append(w[:6])
    return out


def coverage(task: dict, agent: dict) -> tuple[int, str]:
    """Part des mots-clés du nom de la tâche présents dans le texte de l'agent, ramenée à 0-3."""
    task_words = set(tokens(task["name"]))
    agent_words = set(tokens(f"{agent['name']} {agent['description']} {agent['instructions']}"))
    common = sorted(task_words & agent_words)
    if not common:
        return 0, "Aucun mot-clé de la tâche dans le texte de l'agent."
    score = max(1, round(3 * len(common) / len(task_words)))
    return score, f"Mots-clés trouvés : {', '.join(common)} ({len(common)}/{len(task_words)})."


INSTRUCTION_CHECKS = [
    ("Définit un rôle", lambda t: "tu es" in t),
    ("Impose un format de sortie", lambda t: bool(re.search(r"\n\s*(\d\.|-)", t)) or "tableau" in t or "format" in t),
    ("Interdit d'inventer", lambda t: "invente" in t or "jamais" in t),
    ("Prévoit le cas d'une information manquante", lambda t: "manque" in t or "à préciser" in t or "pas précisé" in t or "n'est pas" in t),
    ("Instructions détaillées (300 caractères ou plus)", lambda t: len(t) >= 300),
]


def instruction_quality(agent: dict) -> tuple[float, str]:
    text = agent["instructions"].lower()
    passed = [name for name, check in INSTRUCTION_CHECKS if check(text)]
    missing = [name for name, check in INSTRUCTION_CHECKS if not check(text)]
    note = f"Estimation hors-ligne, sans test réel. Points présents : {', '.join(passed) or 'aucun'}."
    if missing:
        note += f" Manquants : {', '.join(missing)}."
    return len(passed) / len(INSTRUCTION_CHECKS), note


def similarity_matrix(agents: list[dict]) -> list[list[float]]:
    vectors = [Counter(tokens(f"{a['name']} {a['description']} {a['instructions']}")) for a in agents]
    norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in vectors]
    return [
        [round(sum(v1[w] * v2.get(w, 0) for w in v1) / (n1 * n2), 4) for v2, n2 in zip(vectors, norms)]
        for v1, n1 in zip(vectors, norms)
    ]


def offline_evaluation() -> dict:
    agents, profiles = load_agents(), load_profiles()
    result = {
        "meta": {"mode": "offline", "generated_at": datetime.now().isoformat(timespec="seconds")},
        "similarity": {
            "method": "Mots communs (sac de mots)",
            "agent_ids": [a["id"] for a in agents],
            "matrix": similarity_matrix(agents),
            "threshold": OFFLINE_SIM_THRESHOLD,
        },
        "profiles": {},
    }
    for profile in profiles:
        per_agent = {}
        for agent in agents:
            fit = []
            for task in profile["tasks"]:
                cov, why = coverage(task, agent)
                fit.append({"task_id": task["id"], "coverage": cov, "justification": why})
            relevant = any(f["coverage"] > 0 for f in fit)
            score, note = instruction_quality(agent)
            per_agent[agent["id"]] = {
                "fit": fit,
                "reliability": {
                    "score": score if relevant else None,
                    "note": note if relevant else "Hors périmètre de ce profil : non évalué.",
                    "tests": [],
                },
            }
        result["profiles"][profile["id"]] = per_agent
    return result
