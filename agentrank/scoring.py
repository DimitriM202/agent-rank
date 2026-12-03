"""Combinaison des critères en un score sur 100, recommandations et vue « parc ».

Formule (affichée dans le tableau de bord) :
    score = 100 × (w_temps × Temps + w_adéq × Adéquation + w_fiab × Fiabilité + w_usage × Usage)

- Temps      = min(1, minutes gagnées par semaine / 120)
               minutes = Σ tâches  fréquence × durée × taux(couverture)
- Adéquation = meilleure couverture obtenue sur une tâche du profil / 3
- Fiabilité  = moyenne des notes du correcteur sur les cas de test (0 si non testé)
- Usage      = adoption, rétention, satisfaction et abandon combinés (voir usage.py)
"""
import pandas as pd

SAVING_RATE = {0: 0.0, 1: 0.05, 2: 0.20, 3: 0.40}  # part du temps de la tâche économisée
TIME_FULL_MIN = 120  # 2 h gagnées par semaine = note de temps maximale
DEFAULT_WEIGHTS = {"temps": 0.40, "adequation": 0.15, "fiabilite": 0.25, "usage": 0.20}
KEEP_RELIABILITY, RETIRE_SCORE = 0.70, 30  # 0,70 = au moins 3,5/5 en moyenne chez le correcteur
LOW_ADOPTION = 0.25  # moins d'un quart de l'équipe l'utilise
AXES = {"exactitude": "exactitude", "utilite": "utilité", "respect_consignes": "respect des consignes"}
AXIS_ADVICE = {
    "exactitude": "invente ou se trompe : interdire explicitement d'inventer et exiger de signaler les informations manquantes",
    "utilite": "réponses incomplètes ou peu exploitables : revoir le format de sortie pour couvrir l'essentiel de la demande",
    "respect_consignes": "suit mal ses consignes : simplifier et clarifier les instructions",
}
TARGET_ADOPTION = 0.6  # hypothèse de la vue « parc » : adoption atteinte après déploiement

RECO_ORDER = ["Garder", "Améliorer", "Fusionner", "Retirer"]


def minutes_saved(fit: list[dict], tasks: dict) -> float:
    return sum(
        tasks[f["task_id"]]["freq_per_week"] * tasks[f["task_id"]]["duration_min"] * SAVING_RATE[f["coverage"]]
        for f in fit
        if f["task_id"] in tasks
    )


def duplicate_groups(similarity: dict) -> list[list[str]]:
    """Groupes d'agents dont la similarité dépasse le seuil (composantes connexes)."""
    ids, matrix, threshold = similarity["agent_ids"], similarity["matrix"], similarity["threshold"]
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if matrix[a][b] >= threshold:
                parent[root(ids[b])] = root(ids[a])
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(root(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def similarity_of(similarity: dict, a: str, b: str) -> float:
    ids = similarity["agent_ids"]
    return similarity["matrix"][ids.index(a)][ids.index(b)]


def score_profile(evaluation: dict, metrics: pd.DataFrame, profile: dict, agents: list[dict],
                  weights: dict | None = None) -> pd.DataFrame:
    weights = weights or DEFAULT_WEIGHTS
    total = sum(weights.values()) or 1.0
    w = {k: v / total for k, v in weights.items()}
    tasks = {t["id"]: t for t in profile["tasks"]}
    per_agent = evaluation["profiles"][profile["id"]]

    rows = []
    for agent in agents:
        ev = per_agent[agent["id"]]
        minutes = minutes_saved(ev["fit"], tasks)
        max_cov = max(f["coverage"] for f in ev["fit"])
        reliability = ev["reliability"]["score"]
        tests = ev["reliability"]["tests"]
        row = {
            "agent_id": agent["id"],
            "agent": agent["name"],
            "minutes_saved": minutes,
            "max_coverage": max_cov,
            "temps": min(1.0, minutes / TIME_FULL_MIN),
            "adequation": max_cov / 3,
            "fiabilite": reliability,
            "usage": float(metrics.loc[agent["id"], "usage_score"]),
            "adoption": float(metrics.loc[agent["id"], "adoption"]),
            "interdit_invention": "invente" in agent["instructions"].lower(),
        }
        for axis in AXES:  # note moyenne du correcteur sur chaque axe (sur 5)
            row[axis] = sum(t["grades"][axis] for t in tests) / len(tests) if tests else None
        row["score"] = 100 * (
            w["temps"] * row["temps"]
            + w["adequation"] * row["adequation"]
            + w["fiabilite"] * (reliability or 0.0)
            + w["usage"] * row["usage"]
        )
        rows.append(row)
    df = pd.DataFrame(rows).set_index("agent_id")

    groups = duplicate_groups(evaluation["similarity"])
    group_of = {a: g for g in groups for a in g}
    names = {a["id"]: a["name"] for a in agents}
    recos = [recommend(df, aid, group_of.get(aid), names, evaluation["similarity"]) for aid in df.index]
    df["recommandation"] = [r[0] for r in recos]
    df["raison"] = [r[1] for r in recos]
    df["fusionner_avec"] = [r[2] for r in recos]
    df["groupe_doublons"] = [", ".join(group_of[a]) if a in group_of else "" for a in df.index]
    df = df.sort_values("score", ascending=False)
    df.insert(0, "rang", range(1, len(df) + 1))
    return df


def recommend(df: pd.DataFrame, aid: str, group: list[str] | None, names: dict, similarity: dict):
    r = df.loc[aid]
    fiab = r["fiabilite"] or 0.0
    if r["max_coverage"] <= 1:
        why = ("Ne couvre aucune tâche du profil" if r["max_coverage"] == 0
               else "N'apporte qu'une aide marginale (couverture 1/3 au mieux)")
        return "Retirer", f"{why} : inutile de le proposer à ce profil.", ""
    if group:
        relevant = [g for g in group if df.loc[g, "max_coverage"] >= 2]
        best = max(relevant, key=lambda g: df.loc[g, "score"])
        if best != aid:
            sim = similarity_of(similarity, aid, best)
            return ("Fusionner",
                    f"Doublon de « {names[best]} » (similarité {sim:.2f}), qui obtient un meilleur score "
                    f"({df.loc[best, 'score']:.0f} contre {r['score']:.0f}) : n'en garder qu'un, "
                    "en y reprenant les points forts de celui-ci.",
                    best)
    if r["score"] < RETIRE_SCORE:
        return "Retirer", f"Score trop faible ({r['score']:.0f}/100) pour justifier sa maintenance.", ""
    if fiab < KEEP_RELIABILITY:
        axes = {a: r[a] for a in AXES if r.get(a) is not None and not pd.isna(r[a])}
        if not axes:  # mode hors-ligne : pas de test, seulement la qualité des instructions
            return ("Améliorer", f"Fiabilité estimée insuffisante ({fiab:.0%}) : compléter les instructions "
                    "(rôle, format de sortie, interdiction d'inventer, cas d'information manquante).", "")
        weakest = min(axes, key=axes.get)  # en cas d'égalité, l'ordre de AXES fait foi
        advice = AXIS_ADVICE[weakest]
        if weakest == "exactitude" and r["interdit_invention"]:
            advice = ("invente malgré ses consignes : exiger la source de chaque chiffre, ajouter un exemple "
                      "de réponse attendue, ou l'exécuter sur un modèle plus puissant")
        return ("Améliorer", f"Fiabilité insuffisante ({fiab:.0%}), point faible : {AXES[weakest]} "
                f"({axes[weakest]:.1f}/5) — {advice}.", "")
    if r["adoption"] < LOW_ADOPTION:
        return ("Améliorer",
                f"Fiable ({fiab:.0%}) mais méconnu (adoption {r['adoption']:.0%}) : "
                "le faire connaître et former l'équipe.", "")
    return ("Garder",
            f"Utile et fiable : {r['minutes_saved']:.0f} min gagnées par semaine, "
            f"fiabilité {fiab:.0%}, adoption {r['adoption']:.0%}.", "")


def park_summary(evaluation: dict, scores: dict[str, pd.DataFrame], metrics: dict[str, pd.DataFrame],
                 profiles: list[dict], agents: list[dict]) -> dict:
    """Vue d'ensemble : doublons, agents à retirer, heures gagnées si on applique les recommandations.

    Heures gagnées, par profil et par semaine :
      aujourd'hui = Σ tâches  max sur les agents [fréq × durée × taux(couverture) × fiabilité × adoption réelle]
      cible       = idem, limité aux agents gardés ou améliorés, avec adoption = max(adoption réelle, 60 %)
    Le max par tâche évite de compter deux fois deux agents qui font la même chose.
    """
    names = {a["id"]: a["name"] for a in agents}
    per_profile = []
    for p in profiles:
        df, m = scores[p["id"]], metrics[p["id"]]
        ev = evaluation["profiles"][p["id"]]
        kept = set(df.index[df["recommandation"].isin(["Garder", "Améliorer"])])
        now_min = target_min = 0.0
        for task in p["tasks"]:
            base = task["freq_per_week"] * task["duration_min"]
            now, target = 0.0, 0.0
            for aid, agent_ev in ev.items():
                cov = next(f["coverage"] for f in agent_ev["fit"] if f["task_id"] == task["id"])
                gain = base * SAVING_RATE[cov] * (agent_ev["reliability"]["score"] or 0.0)
                adoption = float(m.loc[aid, "adoption"])
                now = max(now, gain * adoption)
                if aid in kept:
                    target = max(target, gain * max(adoption, TARGET_ADOPTION))
            now_min += now
            target_min += target
        per_profile.append({
            "profile_id": p["id"],
            "profil": p["name"],
            "effectif": p["team_size"],
            "min_par_personne_aujourdhui": now_min,
            "min_par_personne_cible": target_min,
            "heures_equipe_gagnees": (target_min - now_min) * p["team_size"] / 60,
        })

    reco = pd.DataFrame({pid: df["recommandation"] for pid, df in scores.items()})
    to_retire = {}
    for aid in reco.index:
        if (reco.loc[aid] == "Retirer").all():
            best = max(scores[p["id"]].loc[aid, "score"] for p in profiles)
            max_cov = max(scores[p["id"]].loc[aid, "max_coverage"] for p in profiles)
            to_retire[aid] = ("ne couvre aucune tâche des trois profils au-delà d'une aide marginale."
                              if max_cov <= 1 else f"score trop faible pour les trois profils (au mieux {best:.0f}/100).")
    remaining = [aid for aid in reco.index if reco.loc[aid].isin(["Garder", "Améliorer"]).any()]

    groups = []
    for g in duplicate_groups(evaluation["similarity"]):
        mean_score = {aid: sum(scores[p["id"]].loc[aid, "score"] for p in profiles) / len(profiles) for aid in g}
        keep = max(g, key=mean_score.get)
        pairs = [(a, b) for i, a in enumerate(g) for b in g[i + 1:]]
        groups.append({
            "agents": g,
            "noms": [names[a] for a in g],
            "a_garder": keep,
            "similarite_min": min(similarity_of(evaluation["similarity"], a, b) for a, b in pairs),
            "score_moyen": mean_score,
        })

    return {
        "profiles": pd.DataFrame(per_profile).set_index("profile_id"),
        "recommendations": reco,
        "to_retire": to_retire,
        "remaining": remaining,
        "groups": groups,
    }
