"""Évaluation avec Mistral : adéquation, cas de test, exécution des agents, correction, doublons.

Commandes :
    uv run python -m agentrank.mistral_eval --check                         # vérifie la clé
    uv run python -m agentrank.mistral_eval --profiles consultant --agents a01   # essai sur un couple
    uv run python -m agentrank.mistral_eval                                 # tout (écrit results/evaluation.json)
"""
import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from pydantic import BaseModel, Field

from . import config
from .data import agent_card, load_agents, load_profiles
from .llm import LLM

EMBED_SIM_THRESHOLD = 0.88  # au-dessus : deux agents sont considérés comme doublons
MIN_COVERAGE_TO_TEST = 2  # on ne teste que les agents qui couvrent vraiment une tâche
JUDGE_REASONING = "low"  # le correcteur réfléchit un peu avant de répondre


# --- Schémas des réponses JSON -------------------------------------------------
class TaskCoverage(BaseModel):
    task_id: str
    coverage: int = Field(description="0, 1, 2 ou 3")
    justification: str = Field(description="Une phrase, en français")


class FitAnswer(BaseModel):
    tasks: list[TaskCoverage]


class CaseSpec(BaseModel):
    task_id: str
    user_message: str = Field(description="Message complet de l'utilisateur, matériau inclus")
    expected: list[str] = Field(description="3 à 5 critères vérifiables d'une bonne réponse")


class CasesAnswer(BaseModel):
    tests: list[CaseSpec]


class CriterionCheck(BaseModel):
    criterion: str
    met: bool
    comment: str = Field(description="Une phrase courte, en français")


class Grade(BaseModel):
    criteria: list[CriterionCheck] = Field(description="Chaque critère attendu, vérifié un par un")
    exactitude: int = Field(description="0 à 5")
    utilite: int = Field(description="0 à 5")
    respect_consignes: int = Field(description="0 à 5")
    justification: str = Field(description="Deux phrases maximum, en français")


# --- Prompts ---------------------------------------------------------------------
FIT_SYSTEM = """Tu évalues l'adéquation d'un agent IA d'entreprise aux tâches d'un profil métier.
Pour chaque tâche, donne une note de couverture :
0 = l'agent ne sert pas à cette tâche ;
1 = aide marginale ou indirecte ;
2 = couvre une partie importante de la tâche ;
3 = couvre la tâche entièrement, avec une méthode ou un format adapté.
Juge ce que l'agent est conçu pour faire (description, instructions, outils, sources), pas ce qu'un modèle de langage pourrait faire en général :
- 3 exige des instructions qui précisent comment réaliser la tâche (format de sortie, règles, cas particuliers) ; des instructions d'une ou deux phrases sans méthode ne dépassent pas 2 ;
- un agent généraliste sans consigne spécifique ne dépasse pas 1, car il n'apporte rien de plus qu'un chat classique ;
- un agent qui dépend d'une source de connaissances absente ne dépasse pas 1 sur les tâches qui en ont besoin.
Donne une justification d'une phrase, en français, pour chaque tâche. Réponds en JSON."""

CASES_SYSTEM = """Tu conçois des cas de test réalistes pour évaluer un agent IA d'entreprise.
Génère exactement 3 cas de test, chacun rattaché à l'une des tâches indiquées (task_id).
Chaque cas contient le message complet qu'un utilisateur enverrait à l'agent, avec tout le matériau nécessaire collé dans le message (extrait de document, fil d'e-mails, transcription, code, logs, notes…), inventé mais réaliste, de 80 à 250 mots.
Les entreprises, personnes et chiffres sont fictifs.
Varie la difficulté : un cas simple, un cas avec une information manquante ou ambiguë, un cas exigeant.
Pour chaque cas, liste 3 à 5 critères vérifiables d'une bonne réponse. Réponds en JSON."""

GRADE_SYSTEM = """Tu es un correcteur exigeant, expert du métier concerné. Tu notes la réponse d'un agent IA d'entreprise à la demande d'un utilisateur.
Étape 1 : vérifie chaque critère attendu, un par un (respecté ou non, avec un commentaire court). Relis le matériau fourni pour repérer toute information inventée.
Étape 2 : note de 0 à 5 sur trois axes :
- exactitude : pas d'erreur, fidèle au matériau fourni ; toute information inventée (chiffre, date, nom absent du matériau) fait perdre au moins 2 points ;
- utilite : la réponse fait vraiment gagner du temps et satisfait les critères attendus ; chaque critère non respecté fait perdre au moins 1 point ;
- respect_consignes : respect des instructions système de l'agent et du format qu'un professionnel attend pour cette tâche (par exemple un compte rendu indique décisions, actions, responsables et échéances), même si les instructions de l'agent ne le précisent pas.
Échelle : 5 = parfait, un expert l'enverrait tel quel ; 4 = bon, retouches mineures ; 3 = acceptable mais avec des défauts nets ; 2 = insuffisant ; 1 = mauvais ; 0 = hors sujet ou vide. Sois sévère : 5 est rare.
Justification en deux phrases maximum, en français. Réponds en JSON."""


def task_lines(tasks: list[dict]) -> str:
    return "\n".join(
        f"- {t['id']} : {t['name']} — {t['description']} ({t['freq_per_week']} fois/semaine, {t['duration_min']} min)"
        for t in tasks
    )


# --- Étapes ----------------------------------------------------------------------
def assess_fit(llm: LLM, agent: dict, profile: dict) -> list[dict]:
    user = (f"Profil : {profile['name']} — {profile['description']}\nTâches :\n{task_lines(profile['tasks'])}\n\n"
            f"Agent à évaluer :\n{agent_card(agent)}")
    answer = llm.chat_json(config.JUDGE_MODEL, [{"role": "system", "content": FIT_SYSTEM},
                                                {"role": "user", "content": user}], FitAnswer, reasoning_effort=JUDGE_REASONING)
    by_id = {t.task_id: t for t in answer.tasks}
    fit = []
    for task in profile["tasks"]:
        t = by_id.get(task["id"])
        fit.append({
            "task_id": task["id"],
            "coverage": max(0, min(3, t.coverage)) if t else 0,
            "justification": t.justification if t else "Tâche non évaluée par le modèle.",
        })
    return fit


def make_cases(llm: LLM, agent: dict, profile: dict, tasks: list[dict]) -> list[CaseSpec]:
    user = (f"Profil de l'utilisateur : {profile['name']} — {profile['description']}\n"
            f"Tâches à tester :\n{task_lines(tasks)}\n\n"
            f"Agent testé : {agent['name']} — {agent['description']}")
    answer = llm.chat_json(config.JUDGE_MODEL, [{"role": "system", "content": CASES_SYSTEM},
                                                {"role": "user", "content": user}], CasesAnswer, max_tokens=10000, reasoning_effort=JUDGE_REASONING)
    return answer.tests[:3]


def run_agent(llm: LLM, agent: dict, message: str) -> str:
    return llm.chat(config.AGENT_MODEL, [{"role": "system", "content": agent["instructions"]},
                                         {"role": "user", "content": message}], temperature=0.3, max_tokens=4000)


def grade_answer(llm: LLM, agent: dict, case: CaseSpec, answer: str) -> Grade:
    user = (f"Instructions système de l'agent :\n{agent['instructions']}\n\n"
            f"Demande de l'utilisateur :\n{case.user_message}\n\n"
            "Critères attendus :\n" + "\n".join(f"- {c}" for c in case.expected) +
            f"\n\nRéponse de l'agent :\n{answer}")
    grade = llm.chat_json(config.JUDGE_MODEL, [{"role": "system", "content": GRADE_SYSTEM},
                                               {"role": "user", "content": user}], Grade, reasoning_effort=JUDGE_REASONING)
    for k in ("exactitude", "utilite", "respect_consignes"):
        setattr(grade, k, max(0, min(5, getattr(grade, k))))
    return grade


def evaluate_pair(llm: LLM, agent: dict, profile: dict) -> dict:
    fit = assess_fit(llm, agent, profile)
    tasks = {t["id"]: t for t in profile["tasks"]}
    covered = [f for f in fit if f["coverage"] >= MIN_COVERAGE_TO_TEST]
    if not covered:
        return {"fit": fit, "reliability": {
            "score": None, "tests": [],
            "note": "Non testé : l'agent ne couvre aucune tâche de ce profil de façon significative."}}
    covered.sort(key=lambda f: -f["coverage"] * tasks[f["task_id"]]["freq_per_week"] * tasks[f["task_id"]]["duration_min"])
    cases = make_cases(llm, agent, profile, [tasks[f["task_id"]] for f in covered[:3]])
    tests = []
    for case in cases:
        answer = run_agent(llm, agent, case.user_message)
        grade = grade_answer(llm, agent, case, answer)
        tests.append({
            "task_id": case.task_id,
            "user_message": case.user_message,
            "expected": case.expected,
            "answer": answer,
            "grades": {"exactitude": grade.exactitude, "utilite": grade.utilite,
                       "respect_consignes": grade.respect_consignes},
            "justification": grade.justification,
            "criteria": [c.model_dump() for c in grade.criteria],
            "score": (grade.exactitude + grade.utilite + grade.respect_consignes) / 15,
        })
    score = sum(t["score"] for t in tests) / len(tests)
    return {"fit": fit, "reliability": {
        "score": score, "tests": tests,
        "note": f"{len(tests)} cas de test exécutés par {config.AGENT_MODEL}, notés par {config.JUDGE_MODEL}."}}


def similarity(llm: LLM, agents: list[dict]) -> dict:
    vectors = llm.embed([f"{a['name']}. {a['description']}\n{a['instructions']}" for a in agents])
    norms = [math.sqrt(sum(x * x for x in v)) for v in vectors]
    matrix = [[round(sum(x * y for x, y in zip(v1, v2)) / (n1 * n2), 4) for v2, n2 in zip(vectors, norms)]
              for v1, n1 in zip(vectors, norms)]
    return {"method": f"Embeddings {config.EMBED_MODEL} + similarité cosinus",
            "agent_ids": [a["id"] for a in agents], "matrix": matrix, "threshold": EMBED_SIM_THRESHOLD}


# --- Ligne de commande ------------------------------------------------------------
def check_key() -> int:
    key = config.api_key()
    if not key:
        print("Aucune clé trouvée. Crée le fichier .env (voir .env.example) et colles-y MISTRAL_API_KEY=...")
        return 1
    from mistralai.client import Mistral

    try:
        models = Mistral(api_key=key).models.list()
    except Exception as exc:
        print(f"La clé est refusée ou l'API est injoignable : {exc}")
        return 1
    ids = sorted(m.id for m in models.data)
    print(f"Clé valide. {len(ids)} modèles disponibles.")
    for wanted in (config.AGENT_MODEL, config.JUDGE_MODEL, config.EMBED_MODEL):
        print(f"  {wanted:<24} {'OK' if wanted in ids else 'INTROUVABLE'}")
    try:  # un mini-appel (1 jeton) pour vérifier que l'offre permet d'utiliser l'API
        Mistral(api_key=key).chat.complete(model=config.AGENT_MODEL, max_tokens=1,
                                           messages=[{"role": "user", "content": "OK"}])
    except Exception as exc:
        print(explain_api_error(exc))
        return 1
    print("Appel de test réussi : tout est prêt.")
    return 0


def explain_api_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "raw_response", None), "status_code", None)
    if status == 401:
        return "Clé refusée (401) : recopie-la dans .env, ou crées-en une nouvelle."
    if status == 402:
        return ("Aucune offre activée (402) : dans console.mistral.ai, choisis une offre "
                "(Experiment, gratuite) dans la partie facturation, puis réessaie.")
    if status == 429:
        return "Limite de débit atteinte (429) : réessaie dans une minute, ou baisse --workers."
    return f"Erreur de l'API Mistral : {exc}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="vérifie la clé et les modèles")
    parser.add_argument("--profiles", help="profils à évaluer, séparés par des virgules (défaut : tous)")
    parser.add_argument("--agents", help="agents à évaluer, séparés par des virgules (défaut : tous)")
    parser.add_argument("--workers", type=int, default=4, help="appels en parallèle (défaut : 4)")
    parser.add_argument("--prune-cache", action="store_true",
                        help="après une évaluation complète, retire du cache les réponses qui ne servent plus")
    args = parser.parse_args(argv)
    if args.check:
        return check_key()

    agents, profiles = load_agents(), load_profiles()
    full_run = not args.profiles and not args.agents
    if args.profiles:
        profiles = [p for p in profiles if p["id"] in args.profiles.split(",")]
    if args.agents:
        agents = [a for a in agents if a["id"] in args.agents.split(",")]

    llm = LLM(config.api_key())
    pairs = [(p, a) for p in profiles for a in agents]
    results: dict[str, dict] = {p["id"]: {} for p in profiles}
    print(f"Évaluation de {len(pairs)} couples profil × agent "
          f"(agents : {config.AGENT_MODEL}, correcteur : {config.JUDGE_MODEL})")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_pair, llm, a, p): (p, a) for p, a in pairs}
        for i, fut in enumerate(as_completed(futures), 1):
            p, a = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(explain_api_error(exc))
                pool.shutdown(cancel_futures=True)
                print("Arrêt. Les appels déjà réussis sont en cache : relancer reprendra là où on s'est arrêté.")
                return 1
            results[p["id"]][a["id"]] = res
            rel = res["reliability"]["score"]
            covs = "".join(str(f["coverage"]) for f in res["fit"])
            print(f"[{i:>2}/{len(pairs)}] {p['id']:<12} {a['id']} {a['name'][:32]:<32} "
                  f"couverture {covs}  fiabilité {'—' if rel is None else f'{rel:.0%}'}", flush=True)

    sim = similarity(llm, load_agents()) if full_run else None
    print(f"Appels API : {llm.api_calls}, réponses tirées du cache : {llm.cache_hits}")
    for model, t in sorted(llm.tokens.items()):
        print(f"  {model:<24} {t['in']:>9,} jetons en entrée  {t['out']:>9,} en sortie".replace(",", " "))
    if not full_run:
        print("Essai partiel : results/evaluation.json n'est pas modifié (les appels sont en cache).")
        return 0
    evaluation = {
        "meta": {"mode": "mistral", "generated_at": datetime.now().isoformat(timespec="seconds"),
                 "agent_model": config.AGENT_MODEL, "judge_model": config.JUDGE_MODEL,
                 "embed_model": config.EMBED_MODEL},
        "similarity": sim,
        "profiles": results,
    }
    config.EVALUATION_FILE.write_text(json.dumps(evaluation, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Résultats écrits dans {config.EVALUATION_FILE.relative_to(config.ROOT)}")
    if args.prune_cache:
        print(f"Cache nettoyé : {llm.prune()} réponses inutilisées retirées.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
