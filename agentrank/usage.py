"""Critère 4 : usage réel, calculé à partir des sessions des 30 derniers jours.

- Adoption : part de l'équipe qui a utilisé l'agent au moins une fois.
- Rétention : parmi les utilisateurs de la 1re quinzaine, part encore active la 2de.
- Satisfaction : pouces haut / (haut + bas), lissée (+1 / +2) pour ne pas
  sur-réagir quand il y a peu de votes.
- Abandon : part des sessions quittées sans résultat.
"""
import pandas as pd

ADOPTION_FULL = 0.5  # 50 % de l'équipe = adoption maximale
USAGE_WEIGHTS = {"adoption": 0.35, "retention": 0.25, "satisfaction": 0.25, "non_abandon": 0.15}
NEUTRAL_RETENTION = 0.5  # quand personne n'a utilisé l'agent en 1re quinzaine


def usage_metrics(usage: pd.DataFrame, profile: dict, agent_ids: list[str]) -> pd.DataFrame:
    df = usage[usage["profile_id"] == profile["id"]]
    midpoint = df["date"].min() + (df["date"].max() - df["date"].min()) / 2 if len(df) else None
    rows = []
    for agent_id in agent_ids:
        s = df[df["agent_id"] == agent_id]
        sessions = len(s)
        users = s["user_id"].nunique()
        up = int((s["feedback"] == "up").sum())
        down = int((s["feedback"] == "down").sum())
        row = {
            "agent_id": agent_id,
            "sessions": sessions,
            "users": users,
            "adoption": users / profile["team_size"],
            "up": up,
            "down": down,
            "satisfaction": (up + 1) / (up + down + 2),
            "abandon_rate": float(s["abandoned"].mean()) if sessions else 0.0,
            "exchanges_mean": float(s["exchanges"].mean()) if sessions else 0.0,
            "retention": None,
        }
        if sessions:
            early = set(s.loc[s["date"] <= midpoint, "user_id"])
            late = set(s.loc[s["date"] > midpoint, "user_id"])
            if early:
                row["retention"] = len(early & late) / len(early)
        row["usage_score"] = usage_score(row)
        rows.append(row)
    return pd.DataFrame(rows).set_index("agent_id")


def usage_score(m: dict) -> float:
    if m["sessions"] == 0:
        return 0.0
    retention = NEUTRAL_RETENTION if m["retention"] is None else m["retention"]
    parts = {
        "adoption": min(1.0, m["adoption"] / ADOPTION_FULL),
        "retention": retention,
        "satisfaction": m["satisfaction"],
        "non_abandon": 1 - m["abandon_rate"],
    }
    return sum(USAGE_WEIGHTS[k] * v for k, v in parts.items())


def daily_sessions(usage: pd.DataFrame, profile_id: str, agent_id: str) -> pd.Series:
    s = usage[(usage["profile_id"] == profile_id) & (usage["agent_id"] == agent_id)]
    return s.groupby("date").size()
