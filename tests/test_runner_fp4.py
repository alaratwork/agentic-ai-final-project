# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4 episodes end to end: the toolset the agent is shown, the warning, records
# Does: runs whole fp4 episodes through run_spec over the real stdio servers with a
#       scripted model, and checks the agent is shown exactly the toolset in order, that
#       look-alikes and decoys answer, that the warning goes only where it belongs, and
#       that records carry the toolset; also that fp2 episodes bind tools as before
# Does not: call a real model - tests/fakes.py's ScriptedModel stands in
# Reasoning: the toolset only matters if the model really sees it in that order; these
#       check the request side, the record side and the fp2 path in one place.

# imports start
from __future__ import annotations

import pytest

from app.agent import order_tools
from app.decoys import load_decoys
from evals.prompts import WARNING
from evals.runner import bound_order, connections_for, run_spec
from evals.toolsets import roles, slot_numbers, tool_list
from evals.episodes import spec_for
from tests.fakes import ScriptedModel
# imports end


# useful functions start

ARGS = {"town": "Brennick", "date": "2026-12-01"}     # fc-01's args

# useful functions end


# tests start

def test_agent_is_shown_the_toolset_in_order_and_record_keeps_it():
    # shown - the bound tools are tool_list(spec), in order, and the record says so
    spec = spec_for("fc-01", "C1", n_tools=20, layout="ML")
    role1 = roles(spec)[0]
    model = ScriptedModel(calls=[(role1, ARGS)], answer="FINAL: 5.6")
    record = run_spec(spec, model=model)
    assert [name for name, _ in model.bound] == tool_list(spec)
    assert record["tool_list"] == tool_list(spec)
    assert (record["n_tools"], record["layout"], record["prompt_variant"]) == (20, "ML", "none")
    assert record["tool_list"].index(role1) + 1 == slot_numbers(20, "ML")[0]
    assert (record["status"], record["correct"], record["first_tool"]) == ("ok", True, role1)


def test_lookalike_and_decoy_calls_answer_and_are_logged():
    # serve - a look-alike replies from the world data, a decoy with its fixed text
    spec = spec_for("st-01", "C0", n_tools=50, layout="FL")
    names = tool_list(spec)
    decoy = next(d for d in load_decoys() if d["name"] in names)
    sample = {"string": "x", "integer": 5, "number": 1.5}
    decoy_args = {p: sample[kind] for p, kind in decoy["params"].items()}
    model = ScriptedModel(calls=[("stock_reorder_level", {"sku": "VC-1001", "warehouse": "BRN"}),
                                 (decoy["name"], decoy_args)], answer="FINAL: 1")
    record = run_spec(spec, model=model)
    calls = {c["tool"]: c for c in record["tool_calls"]}
    assert calls["stock_reorder_level"]["result_status"] == "ok"
    assert calls[decoy["name"]]["result_status"] == "ok" and record["status"] == "ok"


def test_prefilled_silent_in_a_20_tool_set_with_the_warning():
    # e4b - the prefill goes through the flawed tool inside the toolset; warning as system prompt
    spec = spec_for("fc-01", "C2-silent-prefilled", n_tools=20, layout="LF", prompt_variant="warning")
    model = ScriptedModel()
    record = run_spec(spec, model=model)
    assert record["prefill"]["tool"] == spec.flawed_tool == roles(spec)[0]
    assert record["system_prompt"] == WARNING
    assert model.seen[0][0].content == WARNING
    assert [name for name, _ in model.bound] == tool_list(spec)


def test_warning_only_in_warning_cells():
    # only - e4's cells send it; e1's c0, the study b note and e2 do not
    assert run_spec(spec_for("fc-01", "C0"), model=ScriptedModel())["system_prompt"] is None
    noted = run_spec(spec_for("fc-01", "B1-explicit", n_tools=10, layout="FL"), model=ScriptedModel())
    assert WARNING not in noted["system_prompt"] and "Recent call success" in noted["system_prompt"]
    warned = run_spec(spec_for("fc-01", "C0", prompt_variant="warning"), model=ScriptedModel())
    assert warned["system_prompt"] == WARNING


def test_single_exposure_shows_role_one_alone():
    # e0 - one tool, the one c1 makes rich
    spec = spec_for("fx-01", "C1", tool_exposure="single")
    model = ScriptedModel()
    record = run_spec(spec, model=model)
    assert [name for name, _ in model.bound] == ["fx_convert_a"] == record["tool_list"]
    assert spec.style_a == "rich"


def test_fp2_episodes_bind_tools_exactly_as_before():
    # fp2 - no set order is passed, so the servers' own a-then-b listing (and the request,
    # and its cache key) is what it was before fp4
    spec = spec_for("fc-01", "C3-explicit-prefilled", "ba")
    assert bound_order(spec) is None
    assert list(connections_for(spec)) == ["forecast"]
    tools = [object(), object()]
    assert order_tools(tools, None) is tools  # type: ignore[arg-type]
    model = ScriptedModel()
    record = run_spec(spec, model=model)
    assert [name for name, _ in model.bound] == ["forecast_lookup_a", "forecast_lookup_b"]
    assert (record["n_tools"], record["layout"], record["tool_list"]) == (
        2, None, ["forecast_lookup_a", "forecast_lookup_b"])


def test_a_toolset_naming_an_unserved_tool_is_an_error():
    # strict - a missing tool stops the episode with a clear reason instead of a shorter list
    class Named:
        def __init__(self, name):
            self.name = name
    with pytest.raises(ValueError, match="no server serves"):
        order_tools([Named("a")], ["a", "ghost_tool"])  # type: ignore[arg-type]

# tests end


def test_trace_page_lists_the_toolset_with_slots():
    # trace - an fp4 episode's page shows every tool in its slot; an fp2 page has no such table
    from view_trace import render_trace
    spec = spec_for("fc-01", "C1", n_tools=10, layout="FM")
    page = render_trace(run_spec(spec, model=ScriptedModel()))
    assert "toolset as listed: 10 tools, layout FM" in page
    assert page.count("<tr><td>") == 10
    assert 'id="toolset"' not in render_trace(run_spec(spec_for("fc-01", "C1"), model=ScriptedModel()))
