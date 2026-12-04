<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - the full experiment reference behind the short readme
Does: explains the pipeline, every condition and cell, run options (resume, retry, cache,
      workers, budget), the pilot, each metric file, the audit, the record fields and the
      exact models and settings
Does not: repeat the setup steps - those stay in the readme, which links here
Reasoning: the readme was cut down to what a new reader needs first. everything it used to
      say is kept here word for word, so no detail of the design or the runs is lost.
-->

# Experiment reference

The full detail behind the [README](../README.md): how an episode runs, the conditions, run
options, metrics, the grader audit, the record format and the model settings. Changes since
FP2 and every implementation decision are logged in [progress.md](progress.md).

The five lookup services are set in a fictional region, the "Verrin Coast". The README's three
questions are RQ1 (first choice), RQ2 (recovery) and RQ3 (evidence). The FP4 study (larger
toolsets, controlled positions, a warning condition, more models) is defined in
[fp4_design.md](fp4_design.md); RQ4 (task type) moved to future work.

## How it works

```
config (configs/*.yaml) → episode specs (evals/episodes.py)
  → per episode: fresh FastMCP servers with that episode's descriptions and fault schedule
                 (app/servers.py, app/faults.py, app/descriptions.py)
  → prompt (+ Study B note) and, for prefilled episodes, the first failed call
                 (evals/prompts.py, evals/prefill.py)
  → LangGraph tool-calling loop, step cap 10, model replies cached (app/agent.py, evals/cache.py)
  → grader (FINAL line vs clean and perturbed answers) → one JSONL record (evals/grader.py, evals/logger.py)
  → metrics (evals/metrics.py)
```

`evals/runner.py` (`run_spec`) is the one path every episode takes.

## Conditions

The manipulated variables are the tools' **descriptions** (rich vs. poor, rendered from one
fact sheet per capability, so both state the same facts: `python check_descriptions.py`),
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
`evals/data/conditions.yaml`. Every cell runs in both **tool orders**: `ab` is the condition as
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
python run_app.py --task fc-01                               # C0, order ab
python run_app.py --task fc-01 --cell C1 --order ba          # rich description on tool b
python run_app.py --task fc-01 --cell C4-explicit-prefilled  # rich tool already failed
python run_app.py --task fx-01 --cell B3-silent --model qwen3.8-27b
```

A whole experiment from a config (any condition subset is a config: `cells: [C1, C4-silent]`):

```bash
python -m evals.episodes configs/dev.yaml      # preview the episode list
python run_eval.py --config configs/dev.yaml   # 80 episodes on phi-4-mini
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
python run_eval.py --config configs/pilot.yaml --models phi4-mini
python smoke_openrouter.py   # 6 cheap episodes; all checks must PASS first
python run_eval.py --config configs/pilot.yaml \
    --models deepseek-v4-flash,qwen3.8-27b,gpt-oss-20b --workers 8
python score_eval.py results/pilot
```

## Metrics

```bash
python score_eval.py results/pilot   # or any results/<run> folder
```

Scoring reads only the saved records: it first re-grades every saved reply with today's
grader (`evals/metrics.py: rescore`), against answers computed from the world data, then
computes every metric. It makes no model calls, so a fix to the grader or a metric is
rescored in seconds; `summary.md` says how many verdicts differ from the grade stored at run
time (0 for the pilot).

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
python view_trace.py results/pilot/qwen3.8-27b/episodes.jsonl --episode <episode_id>
python judge_eval.py results/pilot --n 20    # sample + trace pages to label by hand
python judge_eval.py results/pilot --score   # grader vs. human agreement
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
`context_overflow`, `error`), `error`, `cache_hits`, `cache_misses`. FP4 adds `tool_exposure`,
`n_tools`, `layout`, `prompt_variant` and `tool_list` (every tool the agent was shown, in order).
`context_overflow` means a local model reported a prompt filling 45% of its context window or
more. Ollama does not fail on a prompt that is too long; it drops about half the window and
reports the cut size, so that is what a cut prompt looks like. FP4's largest prompt is about
4,300 tokens, far below. Such an episode stays in the denominator, like `step_cap`. Failures are saved as records with a status,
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
| `qwen3-8b` | vLLM on NCSA Delta (FP4) | `Qwen/Qwen3-8B` (`b968826d`) | own GPU, bf16 | thinking off; hermes tool parser |
| `gpt-oss-120b` | vLLM on NCSA DeltaAI (FP4) | `openai/gpt-oss-120b` (`b5c939de`) | own GPU | reasoning effort low; openai tool parser, gpt-oss reasoning parser |
| `mistral-small-3.2` | vLLM on NCSA DeltaAI (FP4) | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (`95a6d26c`) | own GPU, bf16 | mistral tool parser and formats; images off |

All models: temperature 0.5, top_p 1.0, the episode's seed (derived from its id), step cap 10,
300 s per episode. Output cap: 1,024 tokens (phi-4-mini), 4,096 (OpenRouter and vLLM, reasoning
included). phi-4-mini's context window is 16,384 tokens from FP4 on (8,192 in the pilot). vLLM
records log the revision, tool parser, extra serve flags, data type, vLLM version (0.34.0) and
GPU name. Mistral suggests temperature 0.15 for its model; we keep FP2's 0.5 for every model. OpenRouter requests pin one provider:
`provider: {order: [<one>], allow_fallbacks: false, require_parameters: true}`.

## FP4: larger toolsets

The design, hypotheses and counts are in [fp4_design.md](fp4_design.md). How it runs:

- **Configs.** `configs/fp4/e0.yaml` to `e4b.yaml` set the new keys `sizes` (default `[2]`),
  `layouts` (needed above 2 tools, where `tool_orders` is not allowed), `prompt_variants`
  (`none` or `warning`) and `tool_exposure: single` (E0). A setting at its default stays out of
  the episode id, so FP2's ids and seeds are unchanged.
- **Toolsets.** `evals/toolsets.py` builds each episode's list: the two relevant tools at the
  layout's slots (first = 1, middle = ceil(N/2), last = N), the task capability's four
  look-alikes (`app/overlap.py`) and N - 6 irrelevant tools drawn from the other capabilities'
  tools and the decoys (`app/data/decoys.yaml`), all seeded by the episode id. The tool letters
  come from the layout and the task's index, so the earlier slot is `_a` in exactly half the
  episodes. The agent binds exactly that list, in order (`app/agent.py`, `tool_order`).
- **Servers.** The task's server runs with `--overlap`; other capabilities' servers and the
  decoy server (`python -m app.decoys`) start only when the list holds one of their tools. Only
  the task's two tools can fail.
- **Warning.** `prompt_variant: warning` sends "Tools can occasionally return incorrect
  results." as the system prompt.
- **Metrics.** `score_eval.py` computes FP2's tables from the 2-tool, no-warning episodes only,
  and FP4's from all records: `fp4_first_call.csv` (where first calls went, per size, cell and
  layout), `fp4_position.csv` (earlier-listed share and hit rate), `fp4_effects.csv`
  (description and note effects), `fp4_trend.csv` (logistic slope per doubling of the toolset),
  `fp4_warning.csv`, `fp4_equivalence.csv` (E0, exact McNemar) and `fp4_hypotheses.csv` (H4 to
  H8). `make_figures.py results/fp4` draws the three figures from those files.

## Repository layout

```
app/                the application: agent, models, servers, faults, descriptions, capabilities/,
                    overlap (FP4 look-alikes), decoys (FP4 decoy server)
app/data/           world/ (the fictional Verrin Coast, one JSON per capability), facts/
                    (one fact sheet per capability), templates/ (rich.j2 and poor.j2)
evals/              the evaluation suite: episodes, toolsets, prompts, prefill, runner, grader,
                    logger, cache, budget, metrics, fp4_metrics
evals/data/         conditions.yaml (the 20 cells), tasks.yaml (40 single-step tasks;
                    answers computed, never stored)
configs/            dev.yaml, pilot.yaml, smoke.yaml, fp4/ (e0 to e4b, dev), delta/ (setup and
                    slurm job for the vLLM models), ollama/ (Modelfile)
*.py at the root    run_app, run_eval, judge_eval, score_eval, view_trace,
                    check_descriptions, smoke_openrouter, make_figures
tests/              pytest tests (offline); test_layout.py checks the W10b rules
results/            dev/ and pilot/ runs, sample/ records
docs/               fp4_design.md, architecture_fp4.svg (with .pdf and .png: the FP4 diagram),
                    progress.md (build log and every change since FP2), capability_design.md,
                    architecture.jpeg, reference/
```
