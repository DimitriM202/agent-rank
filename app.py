"""Tableau de bord AgentRank.  Lancer : uv run streamlit run app.py"""
import json
import re

import altair as alt
import pandas as pd
import streamlit as st

from agentrank import scoring
from agentrank.config import EVALUATION_FILE
from agentrank.data import load_agents, load_profiles, load_usage
from agentrank.heuristics import offline_evaluation
from agentrank.usage import ADOPTION_FULL, USAGE_WEIGHTS, daily_sessions, usage_metrics

st.set_page_config(page_title="AgentRank", page_icon="📊", layout="wide")

RECO_ICON = {"Garder": "🟢", "Améliorer": "🟠", "Fusionner": "🔵", "Retirer": "🔴"}
RECO_COLOR = {"Garder": "green", "Améliorer": "orange", "Fusionner": "blue", "Retirer": "red"}
CRITERIA = {"temps": "Temps gagné", "adequation": "Adéquation", "fiabilite": "Fiabilité", "usage": "Usage"}
CRITERIA_COLORS = ["#E8590C", "#F59F00", "#1971C2", "#2F9E44"]
COVERAGE_LABEL = {0: "○○○ 0 — non couverte", 1: "●○○ 1 — aide marginale", 2: "●●○ 2 — en grande partie",
                  3: "●●● 3 — entièrement"}


# --- Chargement ----------------------------------------------------------------------
@st.cache_data
def load_all():
    agents, profiles, usage = load_agents(), load_profiles(), load_usage()
    ids = [a["id"] for a in agents]
    metrics = {p["id"]: usage_metrics(usage, p, ids) for p in profiles}
    return agents, profiles, usage, metrics


@st.cache_data
def load_mistral_evaluation(mtime: float):
    ev = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
    return ev


@st.cache_data
def load_offline_evaluation():
    return offline_evaluation()


def evaluation_is_complete(ev: dict, agents, profiles) -> bool:
    return all(p["id"] in ev["profiles"] and all(a["id"] in ev["profiles"][p["id"]] for a in agents)
               for p in profiles) and ev.get("similarity")


agents, profiles, usage, metrics = load_all()
agents_by_id = {a["id"]: a for a in agents}
profiles_by_id = {p["id"]: p for p in profiles}

mistral_ev = None
if EVALUATION_FILE.exists():
    candidate = load_mistral_evaluation(EVALUATION_FILE.stat().st_mtime)
    if evaluation_is_complete(candidate, agents, profiles):
        mistral_ev = candidate

# --- Barre latérale ------------------------------------------------------------------
with st.sidebar:
    st.title("📊 AgentRank")
    st.caption("Classer des agents IA selon leur utilité réelle pour un profil.")
    # Le profil et l'agent sont repris dans l'adresse de la page (?profil=...&agent=...) pour partager une vue.
    ids_profils = [p["id"] for p in profiles]
    asked = st.query_params.get("profil")
    profile_id = st.selectbox("Profil", ids_profils, format_func=lambda i: profiles_by_id[i]["name"], key="profil",
                              index=ids_profils.index(asked) if asked in ids_profils else 0)
    st.query_params["profil"] = profile_id
    if mistral_ev:
        source = st.radio("Source des critères", ["Mistral", "Hors-ligne"],
                          captions=["Résultats en cache", "Heuristiques simples, pour comparer"])
    else:
        source = "Hors-ligne"
    with st.expander("Pondération du score"):
        st.caption("Ajuste le poids de chaque critère : le classement se met à jour.")
        weights = {k: st.slider(label, 0, 100, int(100 * scoring.DEFAULT_WEIGHTS[k]), step=5, key=f"w_{k}")
                   for k, label in CRITERIA.items()}
    total_w = sum(weights.values()) or 1
    st.caption(f"Effectif du profil : {profiles_by_id[profile_id]['team_size']} personnes · "
               f"usage mesuré sur 30 jours ({usage['date'].min():%d/%m} – {usage['date'].max():%d/%m/%Y})")

evaluation = mistral_ev if source == "Mistral" else load_offline_evaluation()
profile = profiles_by_id[profile_id]

if source == "Mistral":
    meta = evaluation["meta"]
    st.caption(f"✅ Critères évalués par Mistral le {meta['generated_at'][:10]} — agents exécutés sur "
               f"`{meta['agent_model']}`, correcteur `{meta['judge_model']}`, doublons `{meta['embed_model']}`.")
elif mistral_ev:
    st.info("**Mode hors-ligne choisi.** Adéquation, fiabilité et doublons sont estimés par des heuristiques "
            "simples (mots-clés, qualité apparente des instructions), sans test réel. L'usage est calculé normalement.")
else:
    st.warning("**Mode hors-ligne** : pas d'évaluation Mistral en cache. Adéquation, fiabilité et doublons sont "
               "estimés par des heuristiques simples (mots-clés, qualité apparente des instructions), sans test "
               "réel. L'usage est calculé normalement. Pour l'évaluation complète : ajoute ta clé dans `.env` puis "
               "lance `uv run python -m agentrank.mistral_eval`.")

scores = {p["id"]: scoring.score_profile(evaluation, metrics[p["id"]], p, agents, weights) for p in profiles}
df = scores[profile_id]
m = metrics[profile_id]
tasks = {t["id"]: t for t in profile["tasks"]}


def pct(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.0%}"


tab_rank, tab_agent, tab_park, tab_method = st.tabs(["Classement", "Fiche agent", "Parc d'agents", "Méthode"],
                                                    key="onglet", bind="query-params")

# --- Classement ------------------------------------------------------------------------
with tab_rank:
    st.subheader(f"Classement des agents pour : {profile['name']}")
    counts = df["recommandation"].value_counts()
    cols = st.columns(4)
    for col, reco in zip(cols, scoring.RECO_ORDER):
        col.metric(f"{RECO_ICON[reco]} {reco}", int(counts.get(reco, 0)), border=True)

    table = pd.DataFrame({
        "Rang": df["rang"],
        "Agent": df["agent"],
        "Score": df["score"].round(0),
        "Temps gagné (min/sem.)": df["minutes_saved"].round(0),
        "Fiabilité": (100 * pd.to_numeric(df["fiabilite"], errors="coerce")).round(0),
        "Usage": (100 * df["usage"]).round(0),
        "Recommandation": [f"{RECO_ICON[r]} {r}" for r in df["recommandation"]],
        "Pourquoi": df["raison"],
    })
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=780, on_select="rerun", selection_mode="single-row",
        placeholder="—",
        column_config={
            "Rang": st.column_config.NumberColumn(width="small"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Temps gagné (min/sem.)": st.column_config.NumberColumn(format="%d min"),
            "Fiabilité": st.column_config.NumberColumn(format="%d %%", help="Note moyenne du correcteur sur 3 cas de test"),
            "Usage": st.column_config.NumberColumn(format="%d %%", help="Adoption, rétention, satisfaction, abandon"),
            "Pourquoi": st.column_config.TextColumn(width="large"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    if rows and st.session_state.get("_last_row") != rows[0]:
        st.session_state["_last_row"] = rows[0]
        st.session_state["agent"] = df.index[rows[0]]
    st.caption("Astuce : sélectionne une ligne puis ouvre l'onglet « Fiche agent » pour le détail.")

    st.markdown("##### D'où vient chaque score")
    contrib = df[["agent", "score"]].copy()
    w_norm = {k: v / total_w for k, v in weights.items()}
    for k, label in CRITERIA.items():
        contrib[label] = 100 * w_norm[k] * pd.to_numeric(df[k], errors="coerce").fillna(0)
    long = contrib.melt(id_vars=["agent", "score"], value_vars=list(CRITERIA.values()),
                        var_name="Critère", value_name="Points")
    long["ordre"] = long["Critère"].map({label: i for i, label in enumerate(CRITERIA.values())})
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("agent:N", sort=alt.EncodingSortField("score", op="max", order="descending"), title=None,
                axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        x=alt.X("sum(Points):Q", title="Score sur 100", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Critère:N", scale=alt.Scale(domain=list(CRITERIA.values()), range=CRITERIA_COLORS),
                        sort=list(CRITERIA.values()), legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("ordre:Q"),
        tooltip=["agent", "Critère", alt.Tooltip("Points:Q", format=".1f")],
    ).properties(height=520)
    st.altair_chart(chart, width="stretch")

# --- Fiche agent -------------------------------------------------------------------------
with tab_agent:
    if "agent" not in st.session_state and st.query_params.get("agent") in df.index:
        st.session_state["agent"] = st.query_params["agent"]
    if st.session_state.get("agent") not in df.index:
        st.session_state["agent"] = df.index[0]
    agent_id = st.selectbox("Agent", list(df.index), key="agent",
                            format_func=lambda i: f"#{df.loc[i, 'rang']} — {agents_by_id[i]['name']}")
    st.query_params["agent"] = agent_id
    agent = agents_by_id[agent_id]
    r = df.loc[agent_id]
    ev = evaluation["profiles"][profile_id][agent_id]

    st.subheader(agent["name"])
    st.caption(f"{agent['description']}  ·  Créé par {agent['creator']} le {agent['created_at']}")
    st.badge(f"{r['recommandation']}", icon=None, color=RECO_COLOR[r["recommandation"]])
    st.markdown(f"**Pourquoi :** {r['raison']}")

    c = st.columns(5)
    c[0].metric("Score", f"{r['score']:.0f} / 100", border=True)
    c[1].metric("Temps gagné / semaine", f"{r['minutes_saved']:.0f} min", border=True)
    c[2].metric("Adéquation", f"{int(r['max_coverage'])} / 3", border=True)
    c[3].metric("Fiabilité", pct(r["fiabilite"]), border=True)
    c[4].metric("Usage", pct(r["usage"]), border=True)

    with st.expander("Voir la configuration de l'agent (instructions, outils, sources)"):
        st.markdown(f"**Outils :** {', '.join(agent['tools']) or 'aucun'}  \n"
                    f"**Sources de connaissances :** {', '.join(agent['knowledge_sources']) or 'aucune'}")
        st.code(agent["instructions"], language=None, wrap_lines=True)

    st.markdown("#### 1 · Adéquation au profil et 2 · Temps gagné")
    fit_rows = []
    for f in ev["fit"]:
        t = tasks[f["task_id"]]
        fit_rows.append({
            "Tâche": t["name"],
            "Fréq./sem.": t["freq_per_week"],
            "Durée (min)": t["duration_min"],
            "Couverture": COVERAGE_LABEL[f["coverage"]],
            "Min gagnées/sem.": t["freq_per_week"] * t["duration_min"] * scoring.SAVING_RATE[f["coverage"]],
            "Justification": f["justification"],
        })
    st.dataframe(pd.DataFrame(fit_rows), hide_index=True, width="stretch",
                 column_config={"Min gagnées/sem.": st.column_config.NumberColumn(format="%.0f"),
                                "Justification": st.column_config.TextColumn(width="large")})
    st.caption("Minutes gagnées = fréquence × durée × taux selon la couverture "
               f"(0 → 0 %, 1 → 5 %, 2 → 20 %, 3 → 40 %). Total : **{r['minutes_saved']:.0f} min par semaine "
               f"et par personne**, note de temps = min(1, total / {scoring.TIME_FULL_MIN}).")

    st.markdown("#### 3 · Fiabilité testée")
    rel = ev["reliability"]
    st.caption(rel["note"])
    for i, test in enumerate(rel["tests"], 1):
        g = test["grades"]
        task_name = tasks.get(test["task_id"], {}).get("name", test["task_id"])
        with st.expander(expanded=(i == 1), label=f"Cas {i} — {task_name} — note {test['score']:.0%} "
                         f"(exactitude {g['exactitude']}/5, utilité {g['utilite']}/5, consignes {g['respect_consignes']}/5)"):
            left, right = st.columns(2)
            with left:
                st.markdown("**Demande de l'utilisateur (générée)**")
                st.text(test["user_message"])
                st.markdown("**Critères attendus**")
                st.markdown("\n".join(f"- {e}" for e in test["expected"]))
            with right:
                st.markdown("**Réponse de l'agent**")
                with st.container(border=True, height=420):
                    # Les titres de la réponse sont réduits pour ne pas écraser la mise en page.
                    st.markdown(re.sub(r"^#{1,6}\s", "##### ", test["answer"], flags=re.M))
                st.markdown(f"**Avis du correcteur :** {test['justification']}")
            if test.get("criteria"):
                st.markdown("**Critère par critère**")
                st.markdown("\n".join(f"- {'✅' if c['met'] else '❌'} {c['criterion']} — *{c['comment']}*"
                                       for c in test["criteria"]))

    st.markdown("#### 4 · Usage réel (30 jours)")
    mu = m.loc[agent_id]
    c = st.columns(5)
    c[0].metric("Sessions", int(mu["sessions"]), border=True)
    c[1].metric("Adoption", pct(mu["adoption"]), help=f"{int(mu['users'])} utilisateurs sur {profile['team_size']}", border=True)
    c[2].metric("Rétention", pct(mu["retention"]), help="Utilisateurs de la 1re quinzaine encore actifs la 2de", border=True)
    c[3].metric("Satisfaction", pct(mu["satisfaction"]), help=f"👍 {int(mu['up'])} · 👎 {int(mu['down'])} (lissée)", border=True)
    c[4].metric("Abandon", pct(mu["abandon_rate"]), help="Sessions quittées sans résultat", border=True)
    days = pd.date_range(usage["date"].min(), usage["date"].max())
    st.bar_chart(daily_sessions(usage, profile_id, agent_id).reindex(days, fill_value=0).rename("Sessions"),
                 height=180, color="#2F9E44")

    st.markdown("#### 5 · Doublons")
    sim = evaluation["similarity"]
    idx = sim["agent_ids"].index(agent_id)
    neighbours = sorted(((sim["matrix"][idx][j], other) for j, other in enumerate(sim["agent_ids"]) if other != agent_id),
                        reverse=True)[:3]
    st.caption(f"{sim['method']} — seuil de doublon : {sim['threshold']}")
    st.dataframe(pd.DataFrame([{"Agent proche": agents_by_id[o]["name"], "Similarité": s,
                                "Doublon ?": "oui" if s >= sim["threshold"] else "non"} for s, o in neighbours]),
                 hide_index=True, width="stretch",
                 column_config={"Similarité": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

# --- Parc d'agents -------------------------------------------------------------------------
with tab_park:
    park = scoring.park_summary(evaluation, scores, metrics, profiles, agents)
    hours = park["profiles"]
    st.subheader("Le parc d'agents dans son ensemble")
    c = st.columns(4)
    c[0].metric("Agents après recommandations", f"{len(park['remaining'])}",
                delta=f"{len(park['remaining']) - len(agents)} sur {len(agents)}", delta_color="off", border=True)
    c[1].metric("Groupes de doublons", len(park["groups"]), border=True)
    c[2].metric("Agents à retirer", len(park["to_retire"]), help="« Retirer » pour les trois profils", border=True)
    c[3].metric("Heures gagnées par semaine", f"{hours['heures_equipe_gagnees'].sum():+.0f} h",
                help="Pour les trois équipes, si on applique les recommandations", border=True)

    st.markdown("##### Heures gagnées si on applique les recommandations")
    st.dataframe(pd.DataFrame({
        "Profil": hours["profil"],
        "Effectif": hours["effectif"],
        "Aujourd'hui (min/pers./sem.)": hours["min_par_personne_aujourdhui"].round(0),
        "Cible (min/pers./sem.)": hours["min_par_personne_cible"].round(0),
        "Gain pour l'équipe (h/sem.)": hours["heures_equipe_gagnees"].round(1),
    }), hide_index=True, width="stretch")
    st.caption("Par tâche, on garde le meilleur agent (pas de double comptage) : gain = fréquence × durée × taux de "
               "couverture × fiabilité × adoption. Aujourd'hui : adoption mesurée. Cible : agents gardés ou "
               f"améliorés seulement, adoption portée à {scoring.TARGET_ADOPTION:.0%} au moins (hypothèse).")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Groupes de doublons")
        for g in park["groups"]:
            with st.container(border=True):
                st.markdown(f"**Garder : {agents_by_id[g['a_garder']]['name']}** — similarité ≥ {g['similarite_min']:.2f}")
                for aid in g["agents"]:
                    mark = "✅" if aid == g["a_garder"] else "➡️ fusionner"
                    st.markdown(f"- {agents_by_id[aid]['name']} · score moyen {g['score_moyen'][aid]:.0f} {mark}")
        if not park["groups"]:
            st.caption("Aucun doublon au-dessus du seuil.")
    with right:
        st.markdown("##### Agents à retirer du parc")
        for aid, why in park["to_retire"].items():
            st.markdown(f"- 🔴 **{agents_by_id[aid]['name']}** — {why}")
        if not park["to_retire"]:
            st.caption("Aucun agent n'est à retirer pour les trois profils.")

    st.markdown("##### Recommandation par profil")
    reco = park["recommendations"].copy()
    reco.index = [agents_by_id[a]["name"] for a in reco.index]
    reco.columns = [profiles_by_id[c]["name"] for c in reco.columns]
    st.dataframe(reco.map(lambda v: f"{RECO_ICON[v]} {v}"), width="stretch", height=780)

    st.markdown("##### Carte des similarités entre agents")
    sim = evaluation["similarity"]
    short = {a["id"]: f"{a['id']} {a['name'][:24]}" for a in agents}
    cells = pd.DataFrame([{"A": short[a], "B": short[b], "Similarité": sim["matrix"][i][j]}
                          for i, a in enumerate(sim["agent_ids"]) for j, b in enumerate(sim["agent_ids"])])
    order = [short[a] for a in sim["agent_ids"]]
    off_diag = cells[cells["A"] != cells["B"]]["Similarité"]
    heat = alt.Chart(cells).mark_rect().encode(
        x=alt.X("A:N", sort=order, title=None, axis=alt.Axis(labelAngle=-55, labelOverlap=False, labelLimit=180)),
        y=alt.Y("B:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=180)),
        color=alt.Color("Similarité:Q", scale=alt.Scale(scheme="oranges", domain=[off_diag.min(), 1])),
        tooltip=["A", "B", alt.Tooltip("Similarité:Q", format=".2f")],
    )
    marks = alt.Chart(cells[(cells["Similarité"] >= sim["threshold"]) & (cells["A"] != cells["B"])]).mark_text(
        text="●", color="white").encode(x=alt.X("A:N", sort=order), y=alt.Y("B:N", sort=order))
    st.altair_chart((heat + marks).properties(height=620), width="stretch")
    st.caption(f"{sim['method']}. Un point blanc = au-dessus du seuil de doublon ({sim['threshold']}).")

# --- Méthode -------------------------------------------------------------------------
with tab_method:
    st.subheader("Comment le score est calculé")
    st.markdown("L'utilité n'est pas une note donnée au jugé : elle est décomposée en critères mesurables, "
                "combinés par une formule simple dont tu peux changer les poids dans la barre latérale.")
    w = {k: v / total_w for k, v in weights.items()}
    st.latex(rf"\text{{Score}} = 100 \times \left({w['temps']:.2f}\,T + {w['adequation']:.2f}\,A + "
             rf"{w['fiabilite']:.2f}\,F + {w['usage']:.2f}\,U\right)")
    st.markdown(f"""
| Critère | Comment on le mesure | Source |
|---|---|---|
| **T — Temps gagné** | Σ tâches fréquence × durée × taux de couverture (0 → 0 %, 1 → 5 %, 2 → 20 %, 3 → 40 %), puis min(1, minutes / {scoring.TIME_FULL_MIN}) | Couverture jugée par le modèle |
| **A — Adéquation** | Meilleure couverture obtenue sur une tâche du profil (0 à 3), ramenée sur 1 | Mistral, sortie JSON structurée avec justification |
| **F — Fiabilité** | 3 cas de test réalistes générés à partir des tâches couvertes ; l'agent répond (ses instructions en prompt système) ; un correcteur note exactitude, utilité et respect des consignes sur 5 | Mistral (agent) + Mistral (correcteur) |
| **U — Usage** | {USAGE_WEIGHTS['adoption']:.0%} adoption (plafonnée à {ADOPTION_FULL:.0%} de l'équipe) + {USAGE_WEIGHTS['retention']:.0%} rétention + {USAGE_WEIGHTS['satisfaction']:.0%} satisfaction (pouces, lissée) + {USAGE_WEIGHTS['non_abandon']:.0%} (1 − abandon) | Historique des 30 derniers jours |
| **Doublons** | Embeddings des agents, similarité cosinus ; au-dessus du seuil, les agents forment un groupe | `mistral-embed` |
""")
    st.markdown(f"""
**Recommandation, dans cet ordre :**
1. 🔴 **Retirer** si l'agent ne couvre aucune tâche du profil au-delà d'une aide marginale (couverture ≤ 1).
2. 🔵 **Fusionner** s'il appartient à un groupe de doublons dont un autre membre a un meilleur score.
3. 🔴 **Retirer** si le score est inférieur à {scoring.RETIRE_SCORE}.
4. 🟠 **Améliorer** si la fiabilité est sous {scoring.KEEP_RELIABILITY:.0%} (au moins 3,5/5 en moyenne chez le correcteur) : le conseil vise l'axe le plus faible (exactitude, utilité ou respect des consignes).
5. 🟠 **Améliorer** si l'agent est fiable mais utilisé par moins de {scoring.LOW_ADOPTION:.0%} de l'équipe : le faire connaître.
6. 🟢 **Garder** sinon : utile, fiable et adopté.

**Limites :** les données sont inventées ; les outils des agents (SharePoint, Outlook, recherche web) ne sont pas
simulés, le matériau est collé dans les cas de test ; un modèle qui note un autre modèle reste un juge imparfait
(d'où des justifications affichées et des notes vérifiables) ; 3 cas de test par agent donnent une tendance, pas
une certitude.
""")
