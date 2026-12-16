<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - what the project is, its layout, how to set it up, run each condition and get the metrics
Does: gives a new reader the question, the main findings, the W10b layout and the three
      rules behind it, setup, the commands that matter (score, test, one episode, an
      experiment, the grader audit) and the condition table
Does not: hold the full experiment detail - docs/experiment.md has every run option, metric
      file, record field and model setting
Reasoning: a reader should be able to install, run and read results from this page alone,
      in a few minutes. the depth is one link away instead of in the way.
-->

# Judging a Tool by Its Cover

**Do LLM agents choose tools by how they are described, or by how they behave?**

When an agent has two tools that do the same job, all it sees before its first call is their
names, descriptions and schemas, and where they sit in the list. This project is an evaluation
harness that measures, among 2 to 50 tools:

1. **First choice:** before any evidence, does the description, the slot in the list or the
   name decide which tool gets the first call, and does that change as the toolset grows?
2. **Updating:** after a tool fails with an explicit error or a silent wrong value, does the
   agent switch or check, and does a warning that tools can be wrong make it check?
3. **Evidence:** when shown each tool's recent success rate, does the agent follow it?

The repository is packaged like the W10b example: the application in `app/` (the agent and
the simulated tools it uses), and the evaluation suite that tests it in `evals/`.

## Findings (FP4: 27,440 episodes, seven models, 40 tasks)

- **The name, not the slot.** With two tools, every model gave the first-listed tool 96% to
  100% of its first calls to the pair. Among 10 to 50 tools, in layouts that separate slot from
  name, five models called the tool named `_a` in 77% to 99% of relevant first calls wherever
  it was listed; only Qwen3-14B followed the slot.
- **Descriptions barely matter.** A rich description shifted first calls by at most 11
  points, and by no more at 50 tools than at 2.
- **Evidence moves few models.** At 50 tools, a note with each tool's recent success rate
  moved only gpt-oss-120b and Qwen3-14B by more than 10 points.
- **Visible errors get handled; silent ones don't.** After an explicit error, the six API
  models switched tools in 69% to 100% of episodes. No model ever checked a silent wrong value.
- **A warning does not create checking.** Telling the model that tools can be wrong did not
  change this; it made some models call both tools up front instead.

The paper is [`paper/main.pdf`](paper/main.pdf). The two-tool pilot (FP3: 1,600 episodes, four
models) is in `results/pilot/`, with its grader audit (20/20 against a human, Cohen's kappa 1.00).

## Layout

```
app/                        the application: the agent and the simulated tool environment
├── agent.py                the LangGraph loop: agent node, our own tool node, step cap 10
├── models.py               the seven models (phi-4-mini on Ollama, six on OpenRouter)
├── servers.py              one FastMCP stdio server per capability, exposing tools a and b
├── faults.py               the seeded fault injector: clean, explicit 503, silent wrong value
├── descriptions.py         rich and poor tool descriptions, rendered from one fact sheet
├── overlap.py              FP4: four look-alike tools per capability, never returning an answer
├── decoys.py               FP4: one server for the generic decoy tools in data/decoys.yaml
├── capabilities/           forecast, fx, stock, ferry, staff (base.py: the shared contract)
└── data/                   world/ (the fictional Verrin Coast), facts/, templates/, decoys.yaml
evals/                      the evaluation suite
├── episodes.py             the conditions and tasks, expanded into seeded episode specs
├── toolsets.py             FP4: an episode's tool list, the relevant tools at the layout's slots
├── prompts.py              the user message and the Study B reliability note
├── prefill.py              the already-failed first call of a prefilled episode
├── runner.py               run one episode end to end and return its record
├── grader.py               the FINAL-line check against the clean and the planted answer
├── logger.py               one JSONL record per episode
├── cache.py  budget.py     response cache (free, exact replays) and the spend cap
├── metrics.py              re-grading, rates, Wilson and bootstrap intervals, hypotheses
├── fp4_metrics.py          FP4: position, hit rate, description and note effects, H4 to H8
└── data/                   conditions.yaml (the 20 cells), tasks.yaml (the 40 tasks)
tests/                      offline pytest suite; test_layout.py checks the rules below
configs/                    run configs (dev, smoke, pilot, fp4/), delta/ job scripts, Ollama Modelfile
run_app.py                  run the agent on one task and print every step
run_eval.py                 run a config's episodes and save one record each
judge_eval.py               check the grader against human labels (blind sample, then kappa)
score_eval.py               re-grade saved records and compute the metrics (no model calls)
view_trace.py               render one episode as an HTML page
check_descriptions.py       check that both descriptions state every fact, with no banned word
smoke_openrouter.py         six cheap paid episodes to run before a paid experiment
make_figures.py             FP4's figures (pdf and png) from the metrics csvs
results/<run>/<model>/      episodes.jsonl and manifest.jsonl; results/<run>/metrics/ and audit/
docs/                       FP4 design and architecture diagram, experiment reference, capability design, build log
paper/                      the FP4 paper: main.tex, sections/, figures/, refs.bib, make_tables.py
presentation/               the FP5 talk: slides (pptx) and a pdf copy
```

## Three rules behind this layout

1. **The evaluation tests the app's own code.** `evals/runner.py` imports `run_episode` from
   `app/agent.py` and the tool servers from `app/servers.py`, so there is no second copy of
   the agent to drift. Nothing in `app/` imports `evals/`.
2. **Running and scoring are separate.** `run_eval.py` saves one record per episode, with
   every reply and tool call. `score_eval.py` re-grades each saved reply and computes every
   metric without calling a model, so a fix to the grader or a metric is rescored in seconds.
3. **A condition is a setting.** The 20 cells live in `evals/data/conditions.yaml`, and every
   script takes them by name: `--cell C4-explicit-prefilled`, or `cells: [C1, C4-silent]` in a config.

`tests/test_layout.py` checks all three.

## Running it

Requires Python 3.12, and [Ollama](https://ollama.com) for the local model. Run everything
from this folder.

```bash
git clone https://github.com/alaratwork/agentic-ai-final-project.git
cd agentic-ai-final-project
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ollama pull phi4-mini                                        # local model, with a fixed
ollama create phi4-mini-tools -f configs/ollama/phi4-mini-tools.Modelfile   # tool template
cp example.env .env                                          # paid models: add your OpenRouter key
```

```bash
python score_eval.py results/pilot                           # the numbers (no model calls)
python -m pytest                                             # check the code, all offline

python run_app.py --task fc-01                               # one episode, condition C0
python run_app.py --task fc-01 --cell C4-explicit-prefilled  # any condition, by name
python run_app.py --task fx-01 --cell B3-silent --model qwen3.8-27b

python run_eval.py --config configs/dev.yaml                 # 80 episodes on phi-4-mini
python smoke_openrouter.py                                   # check the paid models first
python run_eval.py --config configs/pilot.yaml --models deepseek-v4-flash,qwen3.8-27b,gpt-oss-20b --workers 4

python judge_eval.py results/pilot --n 20                    # blind sample to label by hand
python judge_eval.py results/pilot --score                   # grader vs. human agreement
python view_trace.py results/pilot/qwen3.8-27b/episodes.jsonl --episode <episode_id>
```

`results/pilot/` already holds the 1,600 pilot episodes, so `score_eval.py` works before you
run anything. It writes CSVs and a `summary.md` to `results/pilot/metrics/` (success, first
choice, switching, evidence effect, cost, failure categories, hypothesis checks), with 95%
intervals. `results/sample/` holds a small sample of records.

Records go to `results/<run>/<model>/episodes.jsonl`: one folder per config, and one file per
model, because every condition shares the same episode ids. Rerunning a command resumes where
it stopped, model replies are cached, and paid runs stop at the config's `budget_usd`.

### Running FP4

The FP4 design is in [`docs/fp4_design.md`](docs/fp4_design.md). Its six configs share the run
name `fp4`, so all of them write to `results/fp4/` under one budget. Use `--cache cache/fp4`, so
no pilot reply is reused.

```bash
python -m evals.episodes configs/fp4/e2.yaml                 # preview: 1,440 episodes per model
python run_eval.py --config configs/fp4/dev.yaml --cache cache/fp4-dev   # 24-episode check, phi-4-mini

python run_eval.py --config configs/fp4/smoke.yaml --models gpt-oss-120b,mistral-small-3.2,qwen3-14b \
    --workers 1 --cache cache/fp4-smoke                      # six-episode tool-call check

for e in e0 e1 e2 e3 e4a e4b; do
  python run_eval.py --config configs/fp4/$e.yaml --models phi4-mini --cache cache/fp4
  python run_eval.py --config configs/fp4/$e.yaml --models deepseek-v4-flash,qwen3.8-27b,gpt-oss-20b \
      --workers 4 --cache cache/fp4
  python run_eval.py --config configs/fp4/$e.yaml --models gpt-oss-120b,mistral-small-3.2 \
      --workers 6 --cache cache/fp4
  python run_eval.py --config configs/fp4/$e.yaml --models qwen3-14b --workers 2 --cache cache/fp4
done
# then rerun any command with --retry-errors until no record has status "error" (rate limits)

python score_eval.py results/fp4                             # fp2 tables + fp4_*.csv + summary.md
python make_figures.py results/fp4                           # results/fp4/figures/*.pdf and *.png
```

`results/fp4/` already holds all 27,440 FP4 episodes (3,920 per model), so the last two
commands reproduce every table and figure in the paper without a model call. A retried episode
adds a second record to the file, and the scorer counts the last record for each episode id,
so some `episodes.jsonl` files have more than 3,920 lines.

The three models added in FP4 (`gpt-oss-120b`, `mistral-small-3.2` and `qwen3-14b`) run
through OpenRouter with DeepInfra pinned, like the other paid models; the exact ids and
settings are in `app/models.py`. Qwen3-14B runs with thinking turned off (`reasoning:
{enabled: false}`). The design planned to serve them with vLLM on the course's GPU allocation,
and `configs/delta/` still holds that route (`setup_env.sh`, `vllm_job.sbatch`, and a pinned
`qwen3-8b` entry in `app/models.py`), but we lost access to the cluster before the runs and used
the OpenRouter fallback the design allows. `docs/progress.md` records the switch and its reasons.
phi-4-mini on Ollama needs the server started with `LLAMA_ARG_CACHE_RAM=0 OLLAMA_NUM_PARALLEL=1`
for long runs; without it, the server's prompt cache grows until the Mac swaps.

### Building the paper

The paper in `paper/` is built from the FP4 records, without a model call. Its tables come
straight from the metric CSVs, and the numbers in its text come from the same CSVs
(`results/fp4/metrics/summary.md` and `fp4_*.csv`). It compiles with
[Tectonic](https://tectonic-typesetting.github.io) (`brew install tectonic` on macOS), which
fetches the LaTeX packages it needs on first use.

```bash
python score_eval.py results/fp4                             # metric csvs and summary.md
python make_figures.py results/fp4                           # figures (pdf and png)
cp results/fp4/figures/fig_*.pdf paper/figures/
python paper/make_tables.py results/fp4/metrics paper/sections   # the four generated tables
cd paper && tectonic -X compile main.tex && cd ..            # writes paper/main.pdf
```

`make_tables.py` writes the hypothesis table, the name-or-slot table, the per-model tables
and the status table (`paper/sections/tab_*.tex`); the model and experiment tables are
written in the section files. The example episode in the appendix is
`python view_trace.py results/fp4/deepseek-v4-flash/episodes.jsonl --episode 6f9b82cfc909`.

## Conditions

| Study | Condition | Descriptions (a / b) | Flawed tool | Reliability note | Prefilled variant |
|---|---|---|---|---|---|
| A | C0 | poor / poor | none | no | no |
| A | C1 | rich / poor | none | no | no |
| A | C2 | poor / poor | one | no | yes |
| A | C3 | rich / poor | the poor one | no | yes |
| A | C4 | rich / poor | the rich one | no | yes |
| B | B1 | poor / poor | one | yes | no |
| B | B2 | rich / poor | the poor one | yes | no |
| B | B3 | rich / poor | the rich one | yes | no |

Each flawed condition runs with explicit errors and with silent ones, which gives the 20 cell
names: `C0`, `C1`, then `C2-explicit`, `C2-silent`, `C2-explicit-prefilled`,
`C2-silent-prefilled`, the same for C3 and C4, and `B1-explicit`, `B1-silent`, the same for B2
and B3. Every cell runs in both tool orders (`--order ab` or `ba`).

## Documentation

- [`docs/experiment.md`](docs/experiment.md): the pipeline, run options, every metric, the
  grader audit, the record format, and the exact models and settings
- [`docs/fp4_design.md`](docs/fp4_design.md): the FP4 design, fixed before its runs:
  experiments, toolset layouts, hypotheses H4 to H8, analysis and budget
- [`docs/capability_design.md`](docs/capability_design.md): the five tools and the task set
- [`docs/progress.md`](docs/progress.md): build log and every design decision

## Team

Alara Hakki, Archit Gupta, Ella Pitts and Jayaditya Peddisetti.
