# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4's toolset builder: slots, composition, seeds, letters, styles, servers
# Does: checks that the two relevant tools land on the layout's slots, that a toolset
#       holds exactly the pair, the four look-alikes and n-6 irrelevant tools, that the
#       same episode always gets the same list, that letters follow the layout, that the
#       other pairs' styles are balanced and that only needed servers start
# Does not: start a server or run an episode - test_runner_fp4.py does
# Reasoning: the toolset is fp4's manipulation; a slot off by one or a repeated tool
#       would change what is measured without any error.

# imports start
from __future__ import annotations

from collections import Counter

import pytest

from app.capabilities import CAPABILITIES
from app.decoys import decoy_names
from app.overlap import overlap_names
from evals.episodes import LAYOUTS, expand_episodes, load_config, spec_for
from evals.toolsets import (DECOYS, irrelevant_pool, max_tools, other_pair_styles, pair_names,
                            roles, servers_for, slot_numbers, slot_of, tool_list, kind_of)
# imports end


# useful functions start

SIZES = (10, 20, 50)


def e2_specs() -> list:
    # specs - fp4 e2 on one model: 1,440 toolsets
    from pathlib import Path
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "fp4" / "e2.yaml")
    return [s for s in expand_episodes(config) if s.model == "phi4-mini"]

# useful functions end


# tests start

def test_slots_are_first_middle_last():
    # slots - middle is ceil(n/2)
    assert slot_numbers(10, "FM") == (1, 5)
    assert slot_numbers(20, "ML") == (10, 20)
    assert slot_numbers(50, "LF") == (50, 1)


@pytest.mark.parametrize("n_tools", SIZES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_relevant_tools_land_on_the_layout_slots(n_tools, layout):
    # place - role 1 at the layout's first letter, role 2 at its second
    spec = spec_for("st-03", "C1", n_tools=n_tools, layout=layout)
    names = tool_list(spec)
    role1, role2 = roles(spec)
    assert (slot_of(names, role1), slot_of(names, role2)) == slot_numbers(n_tools, layout)


@pytest.mark.parametrize("n_tools", SIZES)
def test_toolset_is_pair_plus_four_lookalikes_plus_irrelevant(n_tools):
    # composition - exactly 2 + 4 + (n - 6), no tool twice, all from the right places
    spec = spec_for("fe-02", "C0", n_tools=n_tools, layout="FL")
    names = tool_list(spec)
    assert len(names) == n_tools == len(set(names))
    kinds = Counter(kind_of(n, "ferry") for n in names)
    assert kinds == {"relevant": 2, "overlapping": 4, "irrelevant": n_tools - 6}
    assert set(overlap_names("ferry")) <= set(names)
    assert all(n in irrelevant_pool("ferry") for n in names if kind_of(n, "ferry") == "irrelevant")


def test_same_episode_same_list_different_episodes_differ():
    # seed - from the episode id: identical on every model and rerun, new per episode
    a = spec_for("fc-01", "C0", n_tools=20, layout="FM")
    assert tool_list(a) == tool_list(spec_for("fc-01", "C0", n_tools=20, layout="FM"))
    assert tool_list(a) == tool_list(spec_for("fc-01", "C0", n_tools=20, layout="FM", model="gpt-oss-20b"))
    lists = {tuple(tool_list(s)) for s in e2_specs() if s.n_tools == 20 and s.cell == "C0"}
    assert len(lists) == 40 * 6


def test_role_one_letter_follows_the_tool_order():
    # letters - role 1 is _a in order ab and _b in order ba, wherever it sits
    for spec in e2_specs():
        role1 = roles(spec)[0]
        assert role1.endswith("_a" if spec.tool_order == "ab" else "_b")


def test_earlier_slot_gets_each_letter_half_the_time():
    # unconfounded - across e2 the earlier-listed relevant tool is _a in half the episodes
    letters = Counter()
    for spec in e2_specs():
        names = tool_list(spec)
        a, b = pair_names(spec.capability)
        letters["a" if slot_of(names, a) < slot_of(names, b) else "b"] += 1
    assert letters["a"] == letters["b"] == 720


def test_fp2_pair_and_single_exposure_lists():
    # size 2 - the pair a then b, as in fp2; single shows role 1 alone
    assert tool_list(spec_for("fx-01", "C1")) == ["fx_convert_a", "fx_convert_b"]
    assert tool_list(spec_for("fx-01", "C1", order="ba")) == ["fx_convert_a", "fx_convert_b"]
    assert tool_list(spec_for("fx-01", "C1", tool_exposure="single")) == ["fx_convert_a"]


def test_other_pairs_get_balanced_styles():
    # styles - among other capabilities' pair tools in a list, rich and poor differ by 1 at most
    for spec in (s for s in e2_specs() if s.n_tools == 50):
        names = tool_list(spec)
        styles = other_pair_styles(spec, names)
        listed = [(c, x) for c in CAPABILITIES if c != spec.capability for x in "ab"
                  if f"{CAPABILITIES[c].tool_stem}_{x}" in names]
        count = Counter(styles[c][x] for c, x in listed)
        assert abs(count["rich"] - count["poor"]) <= 1


def test_only_servers_with_a_listed_tool_start():
    # servers - the task's server carries the fault and styles; others start only if needed
    spec = spec_for("sf-04", "B1-explicit", n_tools=10, layout="LF")
    names = tool_list(spec)
    servers = servers_for(spec)
    task = servers["staff"]
    assert task["fault"] == spec.schedule_params() and task["styles"] == spec.styles and task["overlap"]
    for key, server in servers.items():
        if key == DECOYS:
            assert any(n in names for n in decoy_names())
        elif key != "staff":
            held = list(pair_names(key)) + overlap_names(key)
            assert server["fault"] is None and any(n in names for n in held)
    assert set(servers_for(spec_for("sf-04", "C0"))) == {"staff"}


def test_too_many_tools_is_an_error():
    # cap - the pool holds max_tools() tools; a larger size cannot be built
    assert max_tools() >= 50
    with pytest.raises(ValueError, match="more than"):
        spec_for("fc-01", "C0", n_tools=max_tools() + 1, layout="FL")

# tests end
