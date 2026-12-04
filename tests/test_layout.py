# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - the repo keeps the W10b layout and its three rules
# Does: checks that no app/ module imports evals/, that the runner drives the app's own
#       agent and tool servers, that scoring imports no model or runner code, that every
#       condition is picked by name, and that the entry scripts sit at the repo root
# Does not: run an episode - test_prefill.py and test_cache.py run real episodes
#       through the same code
# Reasoning: the layout only helps if its rules hold. an app module that imported the
#       evaluation, or a scorer that could call a model, would break them quietly, so
#       the rules are checked here like any other behavior.

# imports start
from __future__ import annotations

import ast
from pathlib import Path

import app.agent
import app.servers
import evals.runner
from evals.episodes import expand_cells, load_conditions, spec_for
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPTS = ("run_app.py", "run_eval.py", "judge_eval.py", "score_eval.py",
                 "view_trace.py", "check_descriptions.py", "smoke_openrouter.py", "make_figures.py")


def imported_modules(path: Path) -> set[str]:
    # imports - every module a file imports, read from its syntax tree
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found

# useful functions end


# tests start

def test_the_app_never_imports_the_evaluation():
    # rule 1 - the evaluation imports the app, never the other way round
    offenders = {str(p.relative_to(REPO_ROOT)): sorted(m for m in imported_modules(p)
                                                      if m == "evals" or m.startswith("evals."))
                 for p in (REPO_ROOT / "app").rglob("*.py")}
    assert {f: m for f, m in offenders.items() if m} == {}


def test_the_evaluation_runs_the_apps_own_agent_and_servers():
    # rule 1 - no second copy of the agent: the runner uses app.agent and app.servers
    assert evals.runner.run_episode is app.agent.run_episode
    assert evals.runner.stdio_connection is app.servers.stdio_connection


def test_scoring_imports_no_model_or_runner_code():
    # rule 2 - score_eval.py and the metrics read saved records only, so they cannot call a model
    model_code = {"app.models", "app.agent", "evals.runner", "evals.cache", "langchain_openai",
                  "langchain_ollama"}
    # fp4 - its metrics, the toolset builder they read and the figure script, the same rule
    for path in (REPO_ROOT / "score_eval.py", REPO_ROOT / "evals" / "metrics.py",
                 REPO_ROOT / "evals" / "fp4_metrics.py", REPO_ROOT / "evals" / "toolsets.py",
                 REPO_ROOT / "make_figures.py"):
        assert imported_modules(path) & model_code == set(), path.name


def test_every_condition_is_picked_by_name():
    # rule 3 - a cell name from conditions.yaml is all a script needs to build its episode
    names = [cell.name for cell in expand_cells(load_conditions())]
    assert len(names) == 20
    for name in names:
        assert spec_for("fc-01", name).cell == name


def test_the_entry_scripts_sit_at_the_repo_root():
    # layout - the commands in the readme run from the root, as in W10b
    assert all((REPO_ROOT / name).is_file() for name in ENTRY_SCRIPTS)
    assert not (REPO_ROOT / "scripts").exists() and not (REPO_ROOT / "harness").exists()
    assert (REPO_ROOT / "example.env").is_file()

# tests end
