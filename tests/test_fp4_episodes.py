# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4's episode settings: toolset sizes, layouts, tool letters, the warning
# Does: checks each fp4 config's episode count (3,920 per model in all), that fp2 ids
#       stay the same, that ids never collide across experiments, that the letters are
#       balanced across tasks, and that a bad fp4 setting is an error
# Does not: build a toolset or run an episode - test_toolsets.py and test_runner_fp4.py do
# Reasoning: the counts and ids are what docs/fp4_design.md commits to; a wrong count or
#       a collision would silently change the study.

# imports start
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from evals.episodes import (LAYOUTS, expand_episodes, letter_order, load_config, load_tasks,
                            spec_for)
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
FP4 = {"e0": 80, "e1": 1600, "e2": 1440, "e3": 480, "e4a": 160, "e4b": 160}


def fp4_specs(name: str, model: str = "phi4-mini") -> list:
    # specs - one fp4 config, one model
    config = load_config(REPO_ROOT / "configs" / "fp4" / f"{name}.yaml")
    return [s for s in expand_episodes(config) if s.model == model]


def _config(**overrides) -> dict:
    # config - a small valid size-2 config, changed by overrides
    base = {"name": "t", "models": ["phi4-mini"], "tasks": ["fc-01"], "cells": ["C0"],
            "tool_orders": ["ab"], "reps": 1}
    return base | overrides

# useful functions end


# tests start

@pytest.mark.parametrize("name, count", FP4.items())
def test_each_fp4_config_gives_its_designed_count(name, count):
    # count - docs/fp4_design.md, per model
    assert len(fp4_specs(name)) == count


def test_fp4_totals_3920_per_model_with_unique_ids():
    # total - every experiment in one run folder, so no two may share an id
    ids = [s.episode_id for name in FP4 for s in fp4_specs(name)]
    assert len(ids) == 3920
    assert len(set(ids)) == 3920


def test_fp2_ids_do_not_change():
    # stable - an fp4 setting at its default stays out of the id, so a size-2 spec
    # with no warning is the same episode as before fp4
    pilot = load_config(REPO_ROOT / "configs" / "pilot.yaml")
    pilot_ids = {(s.task_id, s.cell, s.tool_order): s.episode_id
                 for s in expand_episodes(pilot) if s.model == "phi4-mini"}
    e1 = {(s.task_id, s.cell, s.tool_order): s.episode_id for s in fp4_specs("e1")}
    shared = set(pilot_ids) & set(e1)
    assert len(shared) == 400
    assert all(pilot_ids[k] == e1[k] for k in shared)


def test_size_layout_and_warning_are_part_of_the_id():
    # distinct - each fp4 setting makes a different episode with its own seed
    base = spec_for("fc-01", "C0")
    warned = spec_for("fc-01", "C0", prompt_variant="warning")
    big = spec_for("fc-01", "C0", n_tools=20, layout="FL")
    other = spec_for("fc-01", "C0", n_tools=20, layout="LF")
    assert len({base.episode_id, warned.episode_id, big.episode_id, other.episode_id}) == 4
    assert (big.n_tools, big.layout, warned.prompt_variant) == (20, "FL", "warning")


def test_letters_are_balanced_in_every_layout():
    # letters - each (cell, size, layout) has 20 tasks in each order
    groups = Counter((s.cell, s.n_tools, s.layout, s.tool_order) for s in fp4_specs("e2"))
    assert set(groups.values()) == {20}
    # each task sees both orders across the six layouts, three times each
    per_task = Counter((s.task_id, s.tool_order) for s in fp4_specs("e2") if s.cell == "C0"
                       and s.n_tools == 10)
    assert set(per_task.values()) == {3}


def test_letter_order_alternates_with_task_and_layout():
    # parity - neighbors in task index or layout index get opposite letters
    assert letter_order(0, "FM") == "ab" and letter_order(1, "FM") == "ba"
    assert letter_order(0, "MF") == "ba"
    assert [letter_order(0, layout) for layout in LAYOUTS] == ["ab", "ba"] * 3


def test_letters_do_not_depend_on_which_tasks_a_config_picks():
    # index - from the whole task file, so a one-task config gives the same letters
    tasks = list(load_tasks())
    full = {(s.task_id, s.layout): s.tool_order for s in fp4_specs("e2") if s.n_tools == 50}
    one = spec_for(tasks[7], "C0", n_tools=50, layout="ML")
    assert one.tool_order == full[(tasks[7], "ML")]


def test_single_exposure_runs_role_one_alone():
    # e0 - c0 shows the poor tool alone, c1 the rich one
    specs = fp4_specs("e0")
    assert {s.tool_exposure for s in specs} == {"single"}
    assert {s.cell: s.style_a for s in specs} == {"C0": "poor", "C1": "rich"}


@pytest.mark.parametrize("overrides, message", [
    ({"sizes": [10]}, "tool_orders only applies to size 2"),
    ({"sizes": [10], "tool_orders": None}, "layouts is required"),
    ({"sizes": [2, 10]}, "layouts is required"),
    ({"layouts": ["FL"]}, "layouts only applies"),
    ({"sizes": [4]}, "at least 6"),
    ({"sizes": [10, 10]}, "no repeats"),
    ({"prompt_variants": ["shout"]}, "unknown prompt_variants"),
    ({"tool_exposure": "single", "sizes": [10], "layouts": ["FL"]}, "tool_orders only|leave tool_exposure"),
])
def test_bad_fp4_settings_are_errors(overrides, message):
    # strict - a wrong fp4 setting stops the run instead of changing the study
    config = _config(**overrides)
    if config.get("tool_orders") is None:
        config.pop("tool_orders", None)
    with pytest.raises(ValueError, match=message):
        expand_episodes(config)


def test_large_toolset_needs_layouts_not_orders():
    # valid - sizes above 2 with layouts and no tool_orders
    config = _config(sizes=[10], layouts=["FL", "LF"])
    config.pop("tool_orders")
    specs = expand_episodes(config)
    assert [(s.n_tools, s.layout) for s in specs] == [(10, "FL"), (10, "LF")]

# tests end
