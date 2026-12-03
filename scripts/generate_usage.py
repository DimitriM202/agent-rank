"""Génère un historique d'usage inventé sur 30 jours (novembre 2026), avec une graine fixe.

Chaque ligne est une session : date, profil, utilisateur, agent, nombre d'échanges,
pouce (up / down / vide) et abandon (1 si l'utilisateur a quitté sans résultat).

Les paramètres « cachés » ci-dessous décrivent le comportement réel des équipes.
Ils ne sont jamais lus par l'évaluation : AgentRank doit les retrouver à partir
des sessions seules.

Lancer : uv run python scripts/generate_usage.py
"""
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
START = date(2026, 11, 1)
DAYS = 30
OUT = Path(__file__).resolve().parent.parent / "data" / "usage.csv"
TEAM_SIZE = {"consultant": 24, "developpeur": 18, "chef_projet": 12}

# (probabilité d'adoption, sessions par semaine, abandon définitif par semaine,
#  probabilité de pouce haut, probabilité d'abandon de session, échanges moyens)
BEHAVIOUR = {
    "consultant": {
        "a01": (0.55, 3.0, 0.05, 0.88, 0.06, 4),
        "a02": (0.45, 3.5, 0.05, 0.85, 0.07, 3),
        "a03": (0.25, 2.0, 0.20, 0.55, 0.20, 2),
        "a07": (0.40, 1.5, 0.15, 0.70, 0.15, 5),
        "a08": (0.65, 2.0, 0.10, 0.50, 0.18, 5),  # populaire mais peu fiable
        "a13": (0.12, 1.5, 0.05, 0.92, 0.05, 4),  # excellent mais méconnu
        "a14": (0.50, 4.0, 0.08, 0.80, 0.08, 2),
        "a15": (0.20, 2.0, 0.25, 0.60, 0.20, 3),
        "a16": (0.10, 1.0, 0.40, 0.40, 0.35, 2),
        "a19": (0.60, 3.0, 0.20, 0.45, 0.40, 2),
        "a20": (0.15, 1.0, 0.50, 0.60, 0.10, 1),
        "a21": (0.20, 0.3, 0.60, 0.25, 0.45, 2),
        "a12": (0.05, 0.5, 0.30, 0.60, 0.20, 3),
    },
    "developpeur": {
        "a04": (0.60, 4.0, 0.05, 0.85, 0.07, 3),
        "a05": (0.45, 3.0, 0.08, 0.78, 0.10, 3),
        "a09": (0.40, 2.0, 0.10, 0.72, 0.12, 3),
        "a10": (0.50, 3.0, 0.12, 0.62, 0.20, 4),
        "a11": (0.20, 1.0, 0.15, 0.70, 0.12, 3),
        "a17": (0.45, 5.0, 0.06, 0.82, 0.05, 1),
        "a18": (0.30, 2.0, 0.15, 0.70, 0.10, 2),
        "a14": (0.20, 2.0, 0.15, 0.75, 0.10, 2),
        "a15": (0.15, 1.5, 0.25, 0.60, 0.15, 2),
        "a19": (0.55, 4.0, 0.15, 0.50, 0.35, 2),
        "a20": (0.10, 1.0, 0.50, 0.60, 0.10, 1),
        "a21": (0.20, 0.3, 0.60, 0.25, 0.45, 2),
    },
    "chef_projet": {
        "a02": (0.70, 4.0, 0.04, 0.88, 0.05, 3),
        "a03": (0.30, 2.0, 0.20, 0.55, 0.20, 2),
        "a06": (0.65, 1.2, 0.05, 0.86, 0.06, 4),
        "a12": (0.35, 0.8, 0.10, 0.75, 0.10, 3),
        "a07": (0.30, 0.5, 0.15, 0.70, 0.15, 4),
        "a14": (0.55, 4.0, 0.08, 0.80, 0.08, 2),
        "a15": (0.25, 2.0, 0.25, 0.60, 0.20, 3),
        "a16": (0.15, 1.0, 0.40, 0.40, 0.35, 2),
        "a19": (0.50, 2.5, 0.20, 0.45, 0.40, 2),
        "a20": (0.20, 1.0, 0.50, 0.60, 0.10, 1),
        "a21": (0.25, 0.3, 0.60, 0.25, 0.45, 2),
    },
}
FEEDBACK_RATE = 0.35  # part des sessions où l'utilisateur clique sur un pouce


def poisson(rng: random.Random, lam: float) -> int:
    """Tirage de Poisson (algorithme de Knuth), suffisant pour de petites valeurs."""
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def generate() -> list[dict]:
    rng = random.Random(SEED)
    days = [START + timedelta(days=i) for i in range(DAYS)]
    workdays = [d for d in days if d.weekday() < 5]
    rows = []
    for profile, agents in BEHAVIOUR.items():
        for u in range(1, TEAM_SIZE[profile] + 1):
            user = f"{profile}-{u:02d}"
            for agent_id, (adopt, per_week, churn, sat, abandon, exch) in agents.items():
                if rng.random() > adopt:
                    continue
                # 60 % des utilisateurs utilisaient déjà l'agent avant novembre.
                start = 0 if rng.random() < 0.6 else rng.randrange(len(workdays))
                for day in workdays[start:]:
                    # Le vendredi, l'utilisateur peut arrêter définitivement d'utiliser l'agent.
                    if day.weekday() == 4 and day != workdays[start] and rng.random() < churn:
                        break
                    for _ in range(poisson(rng, per_week / 5)):
                        abandoned = rng.random() < abandon
                        exchanges = 1 if abandoned else 1 + poisson(rng, exch - 1)
                        feedback = ""
                        if rng.random() < FEEDBACK_RATE:
                            up = rng.random() < (sat * 0.5 if abandoned else sat)
                            feedback = "up" if up else "down"
                        rows.append({
                            "date": day.isoformat(),
                            "profile_id": profile,
                            "user_id": user,
                            "agent_id": agent_id,
                            "exchanges": exchanges,
                            "feedback": feedback,
                            "abandoned": int(abandoned),
                        })
    rows.sort(key=lambda r: (r["date"], r["profile_id"], r["user_id"], r["agent_id"]))
    return rows


if __name__ == "__main__":
    rows = generate()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} sessions écrites dans {OUT.relative_to(OUT.parent.parent)}")
