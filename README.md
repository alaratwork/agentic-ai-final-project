<!--
file:     README.md
project:  judging a tool by its cover (group 9, tokens)
course:   agentic ai
author:   archit gupta
purpose:  setup, how to run each condition, the pilot and the metrics, repo layout, models and settings
updated:  2026-11-29
-->

# Judging a Tool by Its Cover: Description vs. Evidence in LLM Agent Tool Selection

CS 6983 (Agentic AI), Group 9 "Tokens": Alara Hakki, Archit Gupta, Ella Pitts, Jayaditya Peddisetti.

An agent often sees two tools that do the same job, and before its first call it only sees
their names, descriptions and schemas. This harness tests, in a fully simulated MCP
environment, whether a richly described tool attracts the first call (RQ1), whether agents
abandon a failing tool, and whether a rich description slows that down (RQ2), and whether a
shown reliability record beats the description (RQ3). RQ4 (task type) is planned for FP4.

Everything is local and repeatable: five fictional "Verrin Coast" lookup services run as
FastMCP stdio servers, failures come from a seeded schedule, and every run is logged.

## Setup

Requires Python 3.12 and [Ollama](https://ollama.com) (for the local model).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# local model: phi-4-mini with a corrected tool-calling template (see the Modelfile for why)
ollama pull phi4-mini
ollama create phi4-mini-tools -f configs/ollama/phi4-mini-tools.Modelfile

# paid models (OpenRouter): copy the example env file and add your key
cp .env.example .env        # then edit .env; it is git-ignored, never commit it

pytest -q                   # every test runs offline (no Ollama or OpenRouter needed)
```

## How it works

```
config (configs/*.yaml) → episode specs (harness/episodes.py)
  → per episode: fresh FastMCP servers with that episode's descriptions and fault schedule
                 (harness/servers.py, harness/faults.py, harness/descriptions.py)
  → prompt (+ Study B note) and, for prefilled episodes, the first failed call
                 (harness/prompts.py, harness/prefill.py)
  → LangGraph tool-calling loop, step cap 10, model replies cached (harness/agent.py, harness/cache.py)
  → grader (FINAL line vs clean and perturbed answers) → one JSONL record (harness/grader.py, harness/logger.py)
  → metrics (harness/metrics.py)
```

`harness/runner.py` (`run_spec`) is the one path every episode takes.

## Conditions

The manipulated variables are the tools' **descriptions** (rich vs. poor, rendered from one
fact sheet per capability, so both state the same facts: `python scripts/check_descriptions.py`),
**which tool fails** and **how** (explicit `503 Service Unavailable: upstream timeout`, or a
silent, believable wrong value), and in Study B a **reliability note** in the system prompt.

| Study | Condition | Descriptions | Flawed tool | Note | Prefilled too |
|---|---|---|---|---|---|
| A | C0 | equal (poor/poor) | none | no | no |
| A | C1 | rich vs. poor | none | no | no |
| A | C2 | equal (poor/poor) | one | no | yes |
| A | C3 | rich vs. poor | the poor one | no | yes |
| A | C4 | rich vs. poor | the rich one | no | yes |
| B | B1 | equal (poor/poor) | one | yes | no |
| B | B2 | rich vs. poor | the poor one | yes | no |
| B | B3 | rich vs. poor | the rich one | yes | no |

Every flawed condition runs once with explicit and once with silent errors, which gives
**20 cells**: 14 natural (`C0`, `C1`, `C2-explicit`, `C2-silent`, …, `B3-silent`) and 6
prefilled (`C2-explicit-prefilled`, …, `C4-silent-prefilled`). The definitions live in
`configs/conditions.yaml`. Every cell runs in both **tool orders**: `ab` is the condition as
written, and `ba` gives tool b everything tool a had (style and flaw). Tools are always listed
a then b.

- **Natural** episodes: the agent chooses freely and the flawed tool fails 3 of every 10 calls
  (realized success exactly 70%).
- **Prefilled** episodes: the conversation starts with the agent's first call already made to
  the flawed tool and already failed. Every later call to that tool fails the same way.
- **Study B note** (system prompt), computed from the episode's own fault schedule, e.g.
  `Recent call success: forecast_lookup_a 70%, forecast_lookup_b 100%.`

**Held fixed** across conditions: the agent loop and step cap (10), the empty base system
prompt (only Study B adds the note), the user message (task + `FINAL:` instruction),
decoding (temperature 0.5, top_p 1.0, output cap), the servers, data, tool schemas and task
wording.

## Running

One episode (debugging; shows the prompt, every call and the grade):

```bash
python scripts/run_one.py --task fc-01                                  # C0, order ab
python scripts/run_one.py --task fc-01 --cell C1 --order ba             # rich description on tool b
python scripts/run_one.py --task fc-01 --cell C4-explicit-prefilled     # rich tool already failed
python scripts/run_one.py --task fx-01 --cell B3-silent --model qwen3.8-27b
```

A whole experiment from a config (any condition subset is a config: `cells: [C1, C4-silent]`):

```bash
python -m harness.episodes configs/dev.yaml                  # preview the episode list
python scripts/run_experiment.py --config configs/dev.yaml   # 80 episodes on phi-4-mini
```

- Records go to `results/<run>/<model>/episodes.jsonl` as each episode ends. Next to them,
  `manifest.jsonl` gets one line per invocation that ran episodes for that model (config, git
  commit, data hashes, package versions), so running more models into the same run later
  never overwrites it.
- Rerunning the same command **resumes**: episodes already logged are skipped.
  `--retry-errors` reruns episodes whose last record has status `error`. An episode that hits
  the 300 s limit before any model reply is a stuck request and is logged as an `error`; one
  that times out after the model has replied is logged as `timeout` (model behavior, kept).
- Model replies are cached in `cache/` (key: model, provider, settings, seed, tools,
  messages), so a replay costs nothing and gives the same records.
- `--workers N` runs episodes in parallel. `--models a,b` runs a subset of the config's models.
- Configs with paid models need `budget_usd`; the run stops when real provider spend reaches it.

### The FP3 pilot

`configs/pilot.yaml`: 10 tasks (numbers 02 and 06 of each capability) × 20 cells × 2 orders ×
1 rep = 400 episodes per model, on all four models.

```bash
python scripts/run_experiment.py --config configs/pilot.yaml --models phi4-mini
python scripts/smoke_openrouter.py          # 6 cheap episodes; all checks must PASS first
python scripts/run_experiment.py --config configs/pilot.yaml \
    --models deepseek-v4-flash,qwen3.8-27b,gpt-oss-20b --workers 8
python scripts/compute_metrics.py results/pilot
```

## Metrics

```bash
python scripts/compute_metrics.py results/pilot     # or any results/<run> folder
```

Writes CSVs and `summary.md` to `results/<run>/metrics/`, with a 95% Wilson interval for
every proportion:

| File | Contents |
|---|---|
| `success.csv` | task success per cell, with counts by status |
| `first_choice.csv` | rich tool chosen first (C1, C3, C4 natural; the mean of the two tool orders' rates, as FP2 defines it, with the pooled rate next to it), C0 position baseline, C3 vs. C4 check |
| `rq2.csv` | prefilled: Switch@2 and attempts before switching (explicit), verification and over-trust (silent); natural episodes: switching within 2 calls after the agent's own 503 |
| `study_b.csv` | better tool chosen first in B1–B3, evidence effect, description pull |
| `efficiency.csv` | steps, tokens, wall time and cost |
| `failures.csv` | automatically coded failure categories |
| `hypotheses.csv` | H1–H3b estimates next to the FP2 thresholds |

A first choice is the agent's first call to one of the task's two tools; a call to a tool
name that does not exist is counted (`n_off_pair_first`), not treated as a choice.
Differences between conditions use a paired bootstrap over tasks. Kaplan–Meier curves and
McNemar tests are planned for FP4.

## Checking the measures

```bash
python scripts/view_trace.py results/pilot/qwen3.8-27b/episodes.jsonl --episode <episode_id>
python scripts/sample_for_audit.py results/pilot --n 20     # sample + trace pages to label by hand
python scripts/sample_for_audit.py results/pilot --score    # grader vs. human agreement
```

`view_trace.py` writes one self-contained HTML page per episode: both tool descriptions, the
prompt, the prefilled call, every tool call with its injected outcome, the final reply and
the grade. The grader is rule-based (no LLM judge): it reads only the final `FINAL: <value>`
line and compares it with the clean and the perturbed answer.

The audit is blind. `audit/audit_sample.csv` shows the question, the final reply and the
expected answer, and you fill in `human_correct` (yes/no) and `human_notes`. Its trace pages
hide the grade. The grader's verdicts are in `audit/audit_key.csv`, and `--score` joins the
two files and reports agreement, Cohen's kappa and every disagreement.

## Records

One JSON object per episode. Main fields: `episode_id`, `task_id`, `condition`, `cell`,
`study`, `episode_type`, `tool_order`, `rep`, `seed`, `model`, `provider`, `returned_model_id`,
`returned_provider`, `settings`, `styles`, `fault`, `note`, `system_prompt`, `prefill`,
`tool_calls` (tool, args, result, error flag, injected outcome, latency, timestamp),
`first_tool`, `final_text`, `final_answer`, `expected`, `perturbed_answer`, `correct`,
`matches_perturbed`, `steps`, `finish_reasons` (why each model reply ended), `tokens_in`,
`tokens_out`, `cost`, `wall_time`, `status` (`ok`, `no_tool_call`, `step_cap`, `timeout`,
`error`), `error`, `cache_hits`, `cache_misses`. Failures are saved as records with a status,
never dropped: a provider error, a reply the provider cut off (`finish_reason: error`) and a
request with no reply within 300 s are `error` (left out of the rates, rerun by
`--retry-errors`). `--rerun <episode ids>` runs named episodes again whatever their last
record says. A small sample is in `results/sample/`.

## Models and settings

| Short name | Access | Model ID (snapshot) | Provider | Notes |
|---|---|---|---|---|
| `phi4-mini` | Ollama (local) | `phi4-mini-tools:latest` (phi4-mini, Q4_K_M) | local | corrected tool template; digest logged |
| `deepseek-v4-flash` | OpenRouter | `deepseek/deepseek-v4-flash` (`-20260423`) | DeepInfra fp8 | no reasoning parameter |
| `qwen3.8-27b` | OpenRouter | `qwen/qwen3.8-27b` (`-20260814`) | DeepInfra fp8 | reasoning effort low |
| `gpt-oss-20b` | OpenRouter | `openai/gpt-oss-20b` | DeepInfra bf16 | reasoning effort low |

All models: temperature 0.5, top_p 1.0, the episode's seed (derived from its id), step cap 10,
300 s per episode. Output cap: 1,024 tokens (phi-4-mini), 4,096 (OpenRouter, reasoning
included). OpenRouter requests pin one provider:
`provider: {order: [<one>], allow_fallbacks: false, require_parameters: true}`.

## Repository layout

```
configs/            conditions.yaml, dev.yaml, pilot.yaml, smoke.yaml, ollama/ (Modelfile)
data/world/         the fictional Verrin Coast data (one JSON per capability)
data/facts/         one fact sheet per capability; data/templates/ rich.j2 and poor.j2
data/tasks/         tasks.yaml (40 single-step tasks; answers computed, never stored)
harness/            capabilities/, servers, faults, descriptions, episodes, prompts, prefill,
                    agent, models, cache, budget, runner, grader, logger, metrics
scripts/            run_one, run_experiment, smoke_openrouter, compute_metrics,
                    view_trace, sample_for_audit, check_descriptions
tests/              pytest tests (offline)
results/            dev/ and pilot/ runs, sample/ records
docs/               progress.md (build log and every change since FP2), capability_design.md,
                    architecture.jpeg, reference/
```

Changes since FP2 and every implementation decision are logged in `docs/progress.md`.
