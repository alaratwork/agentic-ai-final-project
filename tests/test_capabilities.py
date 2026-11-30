# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - every task has a clean answer and a silent, deterministic perturbation
# Does: checks each of the 40 tasks in tasks.yaml against its capability: the
#       perturbation is silent and the same every time, matching ignores case, serve()
#       applies the clean, explicit and silent outcomes, and model mistakes never reach
#       fault injection
# Does not: start an mcp server or walk every world row - test_servers and
#       test_world_rows do that
# Reasoning: a silent error has to pass for a real answer (same fields and types,
#       status ok) and come out the same on every run, or the silent cells measure
#       noise. the experiment runs these same 40 tasks, so a task with no clean answer
#       fails here before any episode is spent on it.
#
# changed 2026-11-22 (archit gupta): uses the shared capability registry

# imports start
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from harness.capabilities import CAPABILITIES
from harness.capabilities.base import (EXPLICIT_ERROR, InjectedFailure,
                                       check_perturbation)
from harness.capabilities.forecast import ForecastCapability
# imports end


# useful functions start

TASKS_PATH = Path(__file__).resolve().parents[1] / "data" / "tasks" / "tasks.yaml"
TASKS = yaml.safe_load(TASKS_PATH.read_text())["tasks"]

# register - the shared registry in harness/capabilities/__init__.py
# (changed 2026-11-22, archit gupta: was a local dict)


def _cases():
    # skip - tasks whose capability is not written yet
    for task in TASKS:
        marks = () if task["capability"] in CAPABILITIES else (
            pytest.mark.skip(reason=f"{task['capability']} not implemented"),)
        yield pytest.param(task, id=task["id"], marks=marks)


def _flip_case(args: dict) -> dict:
    # vary - same call, different casing
    return {k: v.swapcase() if isinstance(v, str) else v for k, v in args.items()}

# useful functions end


# tests start

@pytest.mark.parametrize("task", list(_cases()))
def test_task_perturbs_silently(task):
    # silent - the wrong result must pass for a real one: check_perturbation wants the
    # same fields and types, status ok, a new graded answer, and the same result twice
    cap = CAPABILITIES[task["capability"]]()
    check_perturbation(cap, task["args"], task["field"])


@pytest.mark.parametrize("task", list(_cases()))
def test_matching_ignores_case(task):
    # case - flipped casing gives the same result and the same perturbation, so how a
    # model capitalizes an argument never changes what it is served
    cap = CAPABILITIES[task["capability"]]()
    clean = cap.lookup(**task["args"])
    flipped = cap.lookup(**_flip_case(task["args"]))
    assert flipped == clean
    assert cap.perturb(task["args"], flipped) == cap.perturb(task["args"], clean)


@pytest.mark.parametrize("task", list(_cases()))
def test_serve_applies_each_outcome(task):
    # serve - clean is the plain lookup, explicit raises the one shared 503, and silent
    # still reports ok
    cap = CAPABILITIES[task["capability"]]()
    assert cap.serve("clean", **task["args"]) == cap.lookup(**task["args"])
    with pytest.raises(InjectedFailure, match=EXPLICIT_ERROR):
        cap.serve("explicit", **task["args"])
    assert cap.serve("silent", **task["args"])["status"] == "ok"


def test_model_mistakes_are_not_faults():
    # check - bad args never reach fault injection, even when explicit is scheduled
    cap = ForecastCapability()
    assert cap.serve("explicit", town="Brennick", date="Dec 1")["status"] == "invalid_argument"
    assert cap.serve("silent", town="Atlantis", date="2026-12-01")["status"] == "not_found"
    assert cap.serve("explicit", town="Brennick", date="2026-12-09")["status"] == "not_found"

# tests end
