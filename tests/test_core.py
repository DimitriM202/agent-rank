import pandas as pd

from agentrank.data import load_agents, load_profiles, load_usage
from agentrank.heuristics import coverage, offline_evaluation, tokens
from agentrank.scoring import duplicate_groups, minutes_saved, park_summary, score_profile
from agentrank.usage import usage_metrics

AGENTS, PROFILES, USAGE = load_agents(), load_profiles(), load_usage()
IDS = [a["id"] for a in AGENTS]


def test_data_shapes():
    assert 18 <= len(AGENTS) <= 22
    assert len(PROFILES) == 3
    assert set(USAGE["agent_id"]) <= set(IDS)
    assert USAGE["date"].dt.month.eq(11).all()


def test_usage_metrics_by_hand():
    usage = pd.DataFrame({
        "date": pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-25", "2026-11-26"]),
        "profile_id": ["p"] * 4,
        "user_id": ["u1", "u2", "u1", "u3"],
        "agent_id": ["x"] * 4,
        "exchanges": [3, 1, 2, 4],
        "feedback": ["up", "down", "up", ""],
        "abandoned": [0, 1, 0, 0],
    })
    m = usage_metrics(usage, {"id": "p", "team_size": 10}, ["x", "y"])
    assert m.loc["x", "adoption"] == 0.3
    assert m.loc["x", "retention"] == 0.5  # u1 revient, u2 non
    assert m.loc["x", "satisfaction"] == (2 + 1) / (3 + 2)
    assert m.loc["x", "abandon_rate"] == 0.25
    assert m.loc["y", "usage_score"] == 0.0


def test_tokens_normalise():
    assert tokens("Synthétiser des E-mails") == ["synthe", "mail"]


def test_offline_coverage_finds_obvious_match():
    task = next(t for t in PROFILES[0]["tasks"] if t["id"] == "c5")  # Traiter ses e-mails
    mails = next(a for a in AGENTS if a["id"] == "a14")
    quote = next(a for a in AGENTS if a["id"] == "a20")
    assert coverage(task, mails)[0] == 3
    assert coverage(task, quote)[0] == 0


def test_minutes_saved_formula():
    tasks = {"t": {"freq_per_week": 5, "duration_min": 30}}
    assert minutes_saved([{"task_id": "t", "coverage": 3}], tasks) == 5 * 30 * 0.40


def test_duplicate_groups_connected_components():
    sim = {"agent_ids": ["a", "b", "c", "d"], "threshold": 0.9,
           "matrix": [[1, .95, .2, .1], [.95, 1, .92, .1], [.2, .92, 1, .1], [.1, .1, .1, 1]]}
    assert duplicate_groups(sim) == [["a", "b", "c"]]


def test_offline_pipeline_end_to_end():
    ev = offline_evaluation()
    metrics = {p["id"]: usage_metrics(USAGE, p, IDS) for p in PROFILES}
    scores = {p["id"]: score_profile(ev, metrics[p["id"]], p, AGENTS) for p in PROFILES}
    for df in scores.values():
        assert df["score"].between(0, 100).all()
        assert df["score"].is_monotonic_decreasing
        assert set(df["recommandation"]) <= {"Garder", "Améliorer", "Fusionner", "Retirer"}
    park = park_summary(ev, scores, metrics, PROFILES, AGENTS)
    assert len(park["remaining"]) < len(AGENTS)
    assert (park["profiles"]["min_par_personne_cible"] >= 0).all()
