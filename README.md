<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - what the project is, how to set it up, run each condition and get the metrics
Does: gives a new reader the question, the pilot results, setup, the three commands that
      matter (one episode, an experiment, the metrics) and the condition table
Does not: hold the full experiment detail - docs/experiment.md has every run option, metric
      file, record field and model setting, word for word from the earlier readme
Reasoning: a reader should be able to install, run and read results from this page alone,
      in a few minutes. the depth is one link away instead of in the way.
-->

# Judging a Tool by Its Cover

**Do LLM agents choose tools by how they are described, or by how they behave?**

When an agent has two tools that do the same job, all it sees before its first call is their
names, descriptions and schemas. This project is an evaluation harness that measures:

1. **First choice:** does a richer description attract the first call?
2. **Recovery:** after a tool fails, does the agent switch, and does a rich description slow that down?
3. **Evidence:** does a shown reliability record outweigh the description?

## Pilot results

- **Position beats description.** Agents almost always called whichever tool was listed first.
  Once list order is balanced, the rich description wins about 50% of first calls (gpt-oss-20b 57%).
- **Visible errors get handled; silent ones don't.** After a `503`, deepseek and qwen switched
  tools every time, gpt-oss 55%, phi-4-mini never. No model ever double-checked a believable
  wrong value. The paid models accepted it in 100% of cases.
- **A reliability note barely helps.** Showing past success rates moved only qwen (68% chose
  the better tool).
- **The grader matches a human** on a blind 20-episode audit (20/20, Cohen's kappa 1.00).

## Project structure

```
harness/     the agent loop, MCP servers, fault injection, grader, logger and metrics
scripts/     command-line entry points (run_one, run_experiment, compute_metrics, ...)
configs/     experiment configs, condition definitions and the Ollama Modelfile
data/        fictional world data, description fact sheets and the 40 tasks
results/     dev and pilot runs, plus a small sample of records in results/sample/
tests/       offline pytest suite
docs/        experiment reference, design notes and the build log
```

## Quickstart

Requires Python 3.12 and [Ollama](https://ollama.com) for the local model.

```bash
git clone https://github.com/alaratwork/agentic-ai-final-project.git
cd agentic-ai-final-project
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# local model, with a fixed tool-calling template (the Modelfile explains why)
ollama pull phi4-mini
ollama create phi4-mini-tools -f configs/ollama/phi4-mini-tools.Modelfile

# paid models only: add your OpenRouter key (.env is git-ignored)
cp .env.example .env

pytest -q    # 393 tests, all offline
```

## Usage

**Run one episode** (prints the prompt, every tool call and the grade):

```bash
python scripts/run_one.py --task fc-01                               # condition C0
python scripts/run_one.py --task fc-01 --cell C4-explicit-prefilled  # any condition
python scripts/run_one.py --task fx-01 --cell B3-silent --model qwen3.8-27b
```

**Run an experiment** from a config. A config picks the models, tasks and conditions
(`cells: [C1, C4-silent]` or `cells: all`):

```bash
python scripts/run_experiment.py --config configs/dev.yaml      # 80 episodes, local model
python scripts/run_experiment.py --config configs/pilot.yaml \
    --models deepseek-v4-flash,qwen3.8-27b,gpt-oss-20b --workers 8
```

Records are written to `results/<run>/<model>/episodes.jsonl`. Rerunning the same command
resumes where it stopped, model replies are cached, and paid runs stop at the config's
`budget_usd`.

**Compute the metrics:**

```bash
python scripts/compute_metrics.py results/pilot
```

This writes CSVs and a `summary.md` to `results/pilot/metrics/` (success, first choice,
switching, evidence effect, cost, failure categories, hypothesis checks), with 95% intervals.


## Documentation

- [`docs/experiment.md`](docs/experiment.md): the pipeline, run options, every metric, the
  grader audit, the record format, and the exact models and settings
- [`docs/capability_design.md`](docs/capability_design.md): the five tools and the task set
- [`docs/progress.md`](docs/progress.md): build log and every design decision

## Team

Alara Hakki, Archit Gupta, Ella Pitts and Jayaditya Peddisetti.
