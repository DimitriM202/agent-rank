"""Vérifie le pipeline Mistral sans réseau, avec un faux client qui imite l'API."""
import json
from types import SimpleNamespace

import pytest

from agentrank import mistral_eval
from agentrank.data import load_agents, load_profiles
from agentrank.llm import LLM, CacheMiss


class FakeMistral:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(complete=self._complete)
        self.embeddings = SimpleNamespace(create=self._embed)

    def _complete(self, model, messages, response_format=None, **_):
        self.calls += 1
        name = response_format["json_schema"]["name"] if response_format else None
        if name == "FitAnswer":
            ids = [line.split(" : ")[0].strip("- ") for line in messages[1]["content"].splitlines() if line.startswith("- ")]
            content = json.dumps({"tasks": [{"task_id": t, "coverage": 3 if i == 0 else 0, "justification": "ok"}
                                            for i, t in enumerate(ids)]})
        elif name == "CasesAnswer":
            content = json.dumps({"tests": [{"task_id": "c1", "user_message": f"cas {i}", "expected": ["x"]}
                                            for i in range(3)]})
        elif name == "Grade":
            content = json.dumps({"criteria": [{"criterion": "x", "met": True, "comment": "ok"}], "exactitude": 4, "utilite": 5, "respect_consignes": 3, "justification": "bien"})
        else:
            content = "réponse de l'agent"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def _embed(self, model, inputs):
        self.calls += 1
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, float(i % 3)]) for i in range(len(inputs))])


def test_evaluate_pair_and_cache(tmp_path):
    agent, profile = load_agents()[0], load_profiles()[0]
    fake = FakeMistral()
    llm = LLM(None, cache_path=tmp_path / "cache.jsonl", client=fake)
    res = mistral_eval.evaluate_pair(llm, agent, profile)
    assert [f["coverage"] for f in res["fit"]][:2] == [3, 0]
    assert len(res["reliability"]["tests"]) == 3
    assert res["reliability"]["score"] == pytest.approx(12 / 15)
    calls = fake.calls  # 1 adéquation + 1 génération + 3 exécutions + 3 corrections
    assert calls == 8

    # Deuxième passage : tout vient du cache, même sans client.
    offline = LLM(None, cache_path=tmp_path / "cache.jsonl")
    again = mistral_eval.evaluate_pair(offline, agent, profile)
    assert again == res and offline.api_calls == 0


def test_cache_miss_without_key(tmp_path):
    with pytest.raises(CacheMiss):
        LLM(None, cache_path=tmp_path / "vide.jsonl").chat("m", [{"role": "user", "content": "x"}])


def test_similarity_matrix(tmp_path):
    llm = LLM(None, cache_path=tmp_path / "c.jsonl", client=FakeMistral())
    sim = mistral_eval.similarity(llm, load_agents()[:4])
    assert sim["matrix"][0][0] == pytest.approx(1.0)
    assert sim["matrix"][0][3] == pytest.approx(1.0)  # même vecteur [1, 0]
