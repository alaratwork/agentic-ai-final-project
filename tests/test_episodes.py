# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - conditions expand to the 20 fp2 cells, configs to stable, correct episode specs
# Does: checks that conditions.yaml gives 20 cells (14 natural, 6 prefilled) laid out as
#       fp2 table 3, that 40 tasks give 1,600 specs per model and rep, that ids are
#       unique and stable, that order "ba" moves style and flaw together, that id and
#       seed match across models, and that a bad conditions file or config is an error
# Does not: run any episode - it stops at the spec and the fault schedule built from it
# Reasoning: every count in the study comes from this expansion, so a lost cell or a
#       model leaking into the episode id would quietly break the design. both a "ba"
#       that forgets to move the flaw and a model in the id were caught by these 29
#       tests in mutation checks.

# imports start
from __future__ import annotations

import copy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from harness.capabilities import CAPABILITIES
from harness.episodes import (EpisodeSpec, expand_cells, expand_episodes, load_conditions,
                              load_config, load_tasks, validate_conditions)
from harness.faults import FaultSchedule
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV = REPO_ROOT / "configs" / "dev.yaml"
CELLS = expand_cells(load_conditions())
BY_CELL = {c.name: c for c in CELLS}


def _config(**overrides) -> dict:
    # config - every task, every cell, both orders, one model, one rep
    base = {"name": "test", "models": ["phi4-mini"], "tasks": "all", "cells": "all",
            "tool_orders": ["ab", "ba"], "reps": 1}
    return base | overrides


def _find(specs, **fields) -> EpisodeSpec:
    # find - exactly one spec must match, so a duplicate or a missing episode fails here
    hits = [s for s in specs if all(getattr(s, k) == v for k, v in fields.items())]
    assert len(hits) == 1, f"{len(hits)} specs match {fields}"
    return hits[0]

# useful functions end


# tests start

# --- cells ---------------------------------------------------------------

def test_conditions_give_20_cells_14_natural_and_6_prefilled():
    # cells - the fp2 design: 14 natural cells plus 6 prefilled, each name used once
    assert len(CELLS) == 20
    types = Counter(c.episode_type for c in CELLS)
    assert types == {"natural": 14, "prefilled": 6}
    assert len({c.name for c in CELLS}) == 20


def test_prefilled_cells_are_c2_c3_c4_with_both_flaw_types():
    # prefilled - only C2, C3 and C4 also run prefilled, once per flaw type; study b never
    prefilled = {(c.condition, c.flaw_type) for c in CELLS if c.episode_type == "prefilled"}
    assert prefilled == {(k, f) for k in ("C2", "C3", "C4") for f in ("explicit", "silent")}


def test_c0_has_equal_descriptions_and_no_flaw():
    # baseline - C0 measures position bias only: poor text on both tools, nothing
    # fails, no note
    c0 = BY_CELL["C0"]
    assert (c0.style_a, c0.style_b, c0.flawed, c0.flaw_type, c0.note) == ("poor", "poor", None, None, False)


@pytest.mark.parametrize("name, rich, flawed", [
    ("C1", "a", None), ("C3-silent", "a", "b"), ("C4-explicit", "a", "a"),
    ("B2-explicit", "a", "b"), ("B3-silent", "a", "a"),
])
def test_rich_and_flawed_tool_match_fp2_table_3(name, rich, flawed):
    # table - which tool is rich and which one fails, per condition, as fp2 table 3
    # sets them
    cell = BY_CELL[name]
    assert {"a": cell.style_a, "b": cell.style_b}[rich] == "rich"
    assert cell.flawed == flawed


def test_only_study_b_shows_the_note():
    # note - the reliability note is shown in B1-B3 and nowhere in study a
    assert all(c.note == (c.study == "B") for c in CELLS)
    assert {c.condition for c in CELLS if c.study == "B"} == {"B1", "B2", "B3"}


def test_equal_description_cells_are_poor_poor():
    # equal - cells with no description difference use poor/poor, the text the 40/40
    # baseline was measured on, so they stay comparable to it
    for c in CELLS:
        if c.condition in ("C0", "C2", "B1"):
            assert (c.style_a, c.style_b) == ("poor", "poor")


def test_bad_conditions_file_is_an_error():
    # typo - an unknown style or a prefilled cell with no flawed tool stops the run
    # instead of changing the study
    doc = load_conditions()
    broken = copy.deepcopy(doc)
    broken["conditions"]["C1"]["styles"]["a"] = "fancy"
    with pytest.raises(ValueError, match="styles"):
        validate_conditions(broken)
    broken = copy.deepcopy(doc)
    broken["conditions"]["C0"]["prefilled"] = True  # nothing fails, so nothing to prefill
    with pytest.raises(ValueError, match="prefilled"):
        validate_conditions(broken)


# --- episode specs -------------------------------------------------------

def test_all_40_tasks_give_1600_specs_per_model_per_rep():
    # total - 20 cells x 2 orders x 40 tasks = 1,600 episodes per model per rep
    assert len(load_tasks()) == 40
    assert len(expand_episodes(_config())) == 20 * 2 * 40


def test_count_scales_with_models_and_reps():
    # two reps of one model; a second model would double it again (phase 11)
    assert len(expand_episodes(_config(reps=2, tasks=["fc-01"]))) == 2 * 20 * 2


def test_dev_config_expands_to_80_specs():
    # dev - configs/dev.yaml is fc-01 and fx-01 over every cell and both orders: 80
    specs = expand_episodes(load_config(DEV))
    assert len(specs) == 80
    assert {s.task_id for s in specs} == {"fc-01", "fx-01"}


def test_same_config_always_gives_identical_specs():
    # stable - the same config gives the same specs, so a resumed run skips exactly
    # the episodes already logged
    assert expand_episodes(_config()) == expand_episodes(_config())


def test_episode_ids_are_unique_and_seeds_vary():
    # unique - one id per episode and nearly every seed different; with one shared
    # seed, phi-4-mini's text-call failure fell on the same seed for all 8 tasks
    specs = expand_episodes(_config(reps=2))
    assert len({s.episode_id for s in specs}) == len(specs)
    assert len({s.seed for s in specs}) > 0.99 * len(specs)


def test_order_ba_swaps_styles_and_flaw():
    # order - "ba" hands tool b everything tool a had, style and flaw together
    specs = expand_episodes(_config(tasks=["fc-01"]))
    ab = _find(specs, cell="C4-explicit", tool_order="ab")
    ba = _find(specs, cell="C4-explicit", tool_order="ba")
    assert (ab.styles, ab.flawed_tool) == ({"a": "rich", "b": "poor"}, "forecast_lookup_a")
    assert (ba.styles, ba.flawed_tool) == ({"a": "poor", "b": "rich"}, "forecast_lookup_b")
    # the rich tool is the flawed one in both orders - only its slot moved
    for s in (ab, ba):
        assert s.styles[s.flawed_tool[-1]] == "rich"


def test_c0_specs_have_equal_descriptions_and_no_flaw_in_both_orders():
    # baseline - C0 stays equal and unflawed after the order swap too
    for s in expand_episodes(_config(cells=["C0"])):
        assert s.styles == {"a": "poor", "b": "poor"}
        assert (s.flawed_tool, s.flaw_type, s.note, s.episode_type) == (None, None, False, "natural")


def test_flawed_tool_belongs_to_the_tasks_capability():
    # belong - the flawed tool is always one of the task's own two tools, never a tool
    # from another capability
    for s in expand_episodes(_config()):
        if s.flawed_tool is not None:
            stem = CAPABILITIES[s.capability].tool_stem
            assert s.flawed_tool in (f"{stem}_a", f"{stem}_b")


def test_seed_and_id_same_across_models_new_across_reps(monkeypatch):
    # pair - a second model must see the same episode (same id, seed, schedule)
    import harness.episodes as episodes
    monkeypatch.setitem(episodes.MODELS, "other-model", {"backend": "ollama", "model": "x"})
    specs = expand_episodes(_config(models=["phi4-mini", "other-model"], tasks=["fx-01"], reps=2))
    by_model = {m: [(s.episode_id, s.seed) for s in specs if s.model == m]
                for m in ("phi4-mini", "other-model")}
    assert by_model["phi4-mini"] == by_model["other-model"]
    rep0 = _find(specs, model="phi4-mini", cell="C1", tool_order="ab", rep=0)
    rep1 = _find(specs, model="phi4-mini", cell="C1", tool_order="ab", rep=1)
    assert rep0.seed != rep1.seed and rep0.episode_id != rep1.episode_id


def test_schedule_params_build_the_right_fault_schedule():
    # schedule - a spec rebuilds its own fault schedule, with the flaw on the tool its
    # order chose
    specs = expand_episodes(_config(tasks=["fc-01"]))
    pre = _find(specs, cell="C3-silent-prefilled", tool_order="ab")
    schedule = FaultSchedule(**pre.schedule_params())
    # prefilled - the flawed tool (b here) fails silently on every call; a is clean
    assert [schedule.decide("forecast_lookup_b") for _ in range(3)] == ["silent"] * 3
    assert schedule.decide("forecast_lookup_a") == "clean"
    natural = _find(specs, cell="C3-explicit", tool_order="ba")
    schedule = FaultSchedule(**natural.schedule_params())
    # natural - exactly 3 of the first 10 calls to the flawed tool fail
    assert natural.flawed_tool == "forecast_lookup_a"
    assert sum(schedule.decide("forecast_lookup_a") == "explicit" for _ in range(10)) == 3


@pytest.mark.parametrize("overrides, message", [
    ({"cells": ["C9"]}, "unknown cells"),
    ({"tasks": ["zz-01"]}, "unknown tasks"),
    ({"models": ["gpt-9"]}, "unknown models"),
    ({"tool_orders": ["ab", "ab"]}, "twice"),
    ({"reps": 0}, "reps"),
    ({"tool_exposure": "some"}, "tool_exposure"),
    ({"seeds": [1, 2]}, "unknown config key"),
])
def test_bad_config_is_an_error(overrides, message):
    # typo - an unknown name or key, a repeat, zero reps or a bad exposure is an
    # error, never a run with fewer episodes
    with pytest.raises(ValueError, match=message):
        expand_episodes(_config(**overrides))


def test_command_line_prints_the_dev_total():
    # cli - python -m harness.episodes prints the dev total and its natural/prefilled split
    run = subprocess.run([sys.executable, "-m", "harness.episodes", "configs/dev.yaml"],
                         cwd=REPO_ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "configs/dev.yaml: 80 episodes" in run.stdout
    assert "natural 56 · prefilled 24" in run.stdout

# tests end
