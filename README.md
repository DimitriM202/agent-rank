# AgentRank

**Rank internal AI agents by how useful they really are, for a given user profile.**

When everyone in a company can build a Copilot-style agent in ten minutes, you quickly end up with dozens of them. Nobody knows which ones actually save time, for whom, which ones quietly invent facts, and which ones do the same job three times.

AgentRank takes a list of agents, a user profile and 30 days of usage logs. It returns a **ranking per profile** and a **recommendation per agent** (keep, improve, merge or retire), with the reasoning behind each one. Usefulness is not a single "vibe score" from an LLM. It is **broken down into measurable criteria**, combined with a simple formula that is shown in the app.

![Ranking for the strategy consultant profile](docs/screenshots/1-ranking.jpg)

> The dashboard is in French: the synthetic dataset describes a French consulting firm.

## What it found on the synthetic fleet

21 agents, 3 profiles (strategy consultant, developer, project manager), 1,576 usage sessions.

- **Real testing beats reading the prompt.** 81 test cases were generated and run. **37 of the 81 answers (46%) scored 2/5 or less on accuracy**, almost always because the agent invented numbers, dates or sources that were not in the input. That includes agents whose instructions explicitly say "never invent a figure".
- **Duplicates detected automatically.** `mistral-embed` found the three groups of look-alike agents (meeting notes, e-mail summaries, commit messages / PR descriptions) and nothing else.
- **A smaller, better fleet.** Applying the recommendations takes the fleet from **21 to 14 agents** and adds about **29 hours saved per week** across the three teams (estimate, see the method).
- **Hidden gems surface.** The "interview guide" agent scores 82% on reliability but only 12% of consultants use it. The recommendation is to promote it, not retire it.

| An agent invents a source: the user gave "800 M€ (Les Echos)", the agent answers "820 M€ (Xerfi)" | The fleet view: duplicates, agents to retire, hours saved |
|---|---|
| ![Test case graded by the judge](docs/screenshots/3-test-case.jpg) | ![Fleet view](docs/screenshots/4-park.jpg) |

## How it works

```mermaid
flowchart LR
    A["Agents<br/>name, instructions, tools, sources"] --> FIT
    P["Profile<br/>tasks × frequency × duration"] --> FIT
    FIT["Fit judge<br/>mistral-large · JSON"] --> TIME["Time saved"]
    FIT --> GEN["Test generator<br/>mistral-large · JSON"]
    GEN --> RUN["Agent runs<br/>mistral-small + the agent's system prompt"]
    RUN --> JUDGE["Grader<br/>mistral-large · rubric"]
    A --> EMB["mistral-embed<br/>cosine similarity"] --> DUP["Duplicate groups"]
    U["30-day usage logs"] --> USE["Adoption · retention<br/>satisfaction · abandon"]
    TIME --> S["Score /100<br/>+ recommendation"]
    FIT --> S
    JUDGE --> S
    USE --> S
    DUP --> S
```

### Five criteria

| Criterion | How it is measured | Source |
|---|---|---|
| **Fit** (A) | For each task of the profile, the model rates coverage from 0 to 3 with a one-sentence justification, as structured JSON. A generic agent cannot score above 1, and a 3 requires instructions that define *how* to do the task. A = best coverage / 3. | `mistral-large-latest` |
| **Time saved** (T) | Σ over tasks of frequency × duration × saving rate (coverage 0 → 0%, 1 → 5%, 2 → 20%, 3 → 40%). T = min(1, minutes per week / 120). | Derived from fit |
| **Tested reliability** (F) | 3 realistic test cases are generated from the tasks the agent covers (with the input material pasted in: e-mails, transcripts, code, reports). The agent answers with its own instructions as system prompt. A grader checks each expected criterion one by one, then scores accuracy, usefulness and instruction-following out of 5. F = mean / 5. | `mistral-small-latest` runs the agent, `mistral-large-latest` grades |
| **Real usage** (U) | From 30 days of sessions: adoption (share of the team; 50% gets full marks), retention (first-half users still active in the second half), satisfaction (thumbs, smoothed) and abandon rate. | Usage logs |
| **Duplicates** | Embeddings of each agent, cosine similarity, connected components above a threshold of 0.88. | `mistral-embed` |

**Score = 100 × (0.40 T + 0.15 A + 0.25 F + 0.20 U)**. The weights can be changed with sliders in the app, and the ranking updates live.

![Score breakdown per agent](docs/screenshots/5-score-breakdown.jpg)

### Recommendation rules (in this order)

1. **Retire** if the agent covers no task of the profile beyond marginal help (coverage ≤ 1).
2. **Merge** if it belongs to a duplicate group where another member scores higher.
3. **Retire** if the score is below 30.
4. **Improve** if reliability is below 70% (3.5/5 on average). The advice targets the weakest axis: inventing facts, incomplete answers, or ignoring instructions.
5. **Improve** if it is reliable but used by less than 25% of the team: promote it.
6. **Keep** otherwise.

The fleet view adds it all up. For each task, only the best agent counts (no double counting). "Today" uses the measured adoption; the "target" uses only the kept or improved agents, with adoption raised to at least 60% (an assumption, shown in the app).

### How Mistral is used

- **Structured outputs.** Every judgement (fit, test cases, grades) is a Pydantic model turned into a strict JSON schema (`response_format`), then validated on the way back.
- **A stronger model grades a smaller one.** Agents run on `mistral-small-latest`, which is what a cheap internal deployment would use. The judge is `mistral-large-latest` with `reasoning_effort="low"`, so it checks the input material before scoring.
- **Embeddings.** `mistral-embed` on name, description and instructions, with cosine similarity for duplicate detection.
- **Reproducible and cheap.** Fixed `random_seed`, temperature 0 for the judge, and a disk cache keyed by a SHA-256 of each request. A full run is about 250 API calls and costs roughly one dollar. Re-running costs nothing.

## Run it

You need [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv if needed.

```bash
git clone https://github.com/DimitriM202/agent-rank.git && cd agent-rank
uv sync
uv run streamlit run app.py
```

The dashboard opens at http://localhost:8501. **No API key is needed**: the Mistral results are cached in `results/`. You can share a specific view with the address, e.g. `?profil=chef_projet&onglet=Fiche+agent&agent=a06`.

To re-run the evaluation yourself, create an API key on [Mistral AI Studio](https://console.mistral.ai). The free plan requires turning on pay-as-you-go for API access. Then:

```bash
cp .env.example .env                                    # paste your key after MISTRAL_API_KEY=
uv run python -m agentrank.mistral_eval --check         # checks the key, the models and billing
uv run python -m agentrank.mistral_eval --profiles consultant --agents a01   # one pair, as a trial
uv run python -m agentrank.mistral_eval                 # everything, writes results/evaluation.json
```

**Offline mode.** Without a key and without cached results, the dashboard still works. Fit, reliability and duplicates are then estimated with simple heuristics (keyword overlap, apparent prompt quality), and a banner says so. You can also switch to this mode in the sidebar to compare it with the Mistral evaluation.

Tests: `uv run pytest` (the Mistral pipeline is tested with a fake client, no network).

## Project layout

```
app.py                     Streamlit dashboard (ranking, agent card, fleet view, method)
agentrank/
  mistral_eval.py          Mistral pipeline: fit, test generation, agent runs, grading, embeddings
  llm.py                   Mistral client with disk cache, retries, token counting
  usage.py                 Adoption, retention, satisfaction, abandon
  scoring.py               Score formula, recommendations, fleet view
  heuristics.py            Offline fallback
data/
  agents.json              21 synthetic agents (good, average, useless, duplicates)
  profiles.json            3 profiles with tasks, frequency and duration
  usage.csv                30 days of sessions, generated by scripts/generate_usage.py (seed 42)
results/
  evaluation.json          Mistral results used by the dashboard
  llm_cache.jsonl          Every Mistral response, so the run can be replayed for free
```

## Data

All data is **synthetic**. The agents, people, companies and numbers are invented, and no real company data is used. The usage generator has hidden "true behaviour" parameters per agent (adoption, churn, satisfaction, abandon). AgentRank never reads them: it has to find them back from the sessions alone.

## Limitations

- **Synthetic data.** The agents were written to cover a range of quality on purpose, so the dataset is a test bench, not evidence about real fleets.
- **Tools are not simulated.** Agents that rely on SharePoint, Outlook or web search receive their input material inside the test message instead.
- **LLM-as-a-judge is imperfect.** The grader is a model too. That is why every grade comes with a justification and a criterion-by-criterion check, so a human can audit it in the app.
- **Three test cases per agent give a trend, not a certainty.** In two runs with different generated test cases, the same agent's reliability moved by up to 7 points.
- **The duplicate threshold was calibrated on this data.** The four intended duplicate pairs sit at 0.88–0.90, and the closest non-duplicate pair at 0.87. The margin is thin.
- **Time saved is an estimate.** It relies on assumed saving rates per coverage level and, for the fleet view, an assumed target adoption.

## License

[MIT](LICENSE)
