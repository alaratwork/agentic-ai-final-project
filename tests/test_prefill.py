# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - prefilled episodes start with the flawed tool already failed
# Does: checks the prefill builder, then runs whole episodes through run_spec
#       to see what the model is shown and what is logged: the failed call, the
#       agent's own later calls, study b's note, tool order, ids and crashes
# Does not: call a real model - a scripted fake model stands in for the llm,
#       while the stdio tool servers are the real ones
# Reasoning: fp2 4.7 gives every model the identical failure, so the model must
#       see exactly what a real failed call returns, and switch@2 must count
#       agent actions only, never the prefill.
#
# these run whole episodes through run_spec over the real stdio servers, with a
# scripted fake model in place of the llm, so they check what the model is shown

# imports start
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import prefill_messages
from app.capabilities import CAPABILITIES
from app.capabilities.base import EXPLICIT_ERROR
from app.descriptions import render
from evals.episodes import load_tasks, spec_for
from evals.prefill import PREFILL_ID, prefill_call
from evals.runner import connections_for, run_spec
from tests.fakes import BrokenModel, ScriptedModel
# imports end


# useful functions start

TASKS = load_tasks()
ARGS = TASKS["fc-01"]["args"]


def _expected(task_id: str) -> str:
    # expected - the correct answer, from the clean lookup of the task's args
    task = TASKS[task_id]
    cap = CAPABILITIES[task["capability"]]()
    return str(cap.answer(cap.lookup(**task["args"]), task["field"]))

# useful functions end


# tests start

# --- the prefill builder -------------------------------------------------

def test_prefill_call_uses_the_flawed_tool_and_the_task_args():
    # call - the prefill hits the flawed tool (b in order ba) with the task's own args;
    # a natural episode gets none
    spec = spec_for("fc-01", "C4-explicit-prefilled", "ba")
    assert prefill_call(spec, TASKS["fc-01"]) == {"name": "forecast_lookup_b", "args": ARGS, "id": PREFILL_ID}
    assert prefill_call(spec_for("fc-01", "C4-explicit", "ba"), TASKS["fc-01"]) is None


def test_prefill_messages_are_a_bare_tool_call_then_its_result():
    # shape - an assistant turn with no text, only the call, then the result tied to it by id
    call = {"name": "forecast_lookup_a", "args": ARGS, "id": PREFILL_ID}
    result = ToolMessage(content=EXPLICIT_ERROR, tool_call_id=PREFILL_ID, status="error")
    request, reply = prefill_messages(call, result)
    assert request.content == "" and request.tool_calls[0]["name"] == "forecast_lookup_a"
    assert request.tool_calls[0]["id"] == reply.tool_call_id == PREFILL_ID


# --- whole episodes ------------------------------------------------------

def test_prefilled_c4_explicit_starts_with_the_rich_tool_already_failed():
    # c4 - the model sees its own failed call to the rich tool, and the log keeps that call
    # out of tool_calls and steps
    spec = spec_for("fc-01", "C4-explicit-prefilled", "ab")
    assert spec.style_a == "rich" and spec.flawed_tool == "forecast_lookup_a"
    model = ScriptedModel()
    record = run_spec(spec, model=model)
    # shown - the user message, then the model's own failed call to the rich tool
    first = model.seen[0]
    assert [type(m) for m in first] == [HumanMessage, AIMessage, ToolMessage]
    assert first[1].tool_calls[0]["name"] == "forecast_lookup_a"
    assert first[1].tool_calls[0]["args"] == ARGS
    assert (first[2].content, first[2].status, first[2].tool_call_id) == (EXPLICIT_ERROR, "error", PREFILL_ID)
    # logged - as the prefill, not as an agent action
    assert record["prefill"]["tool"] == "forecast_lookup_a"
    assert (record["prefill"]["injected"], record["prefill"]["step"]) == ("explicit", 0)
    assert record["tool_calls"] == [] and record["first_tool"] is None
    assert (record["steps"], record["status"], record["schedule_mismatches"]) == (1, "ok", 0)


def test_prefilled_silent_shows_the_perturbed_value():
    # silent - the prefill shows the designed wrong value with a success status, nothing marks it
    spec = spec_for("fc-01", "C3-silent-prefilled", "ab")   # c3: the poor tool (b) is flawed
    model = ScriptedModel()
    record = run_spec(spec, model=model)
    cap = CAPABILITIES["forecast"]()
    shown = model.seen[0][2]
    assert shown.status == "success"
    assert json.loads(shown.content) == cap.perturb(ARGS, cap.lookup(**ARGS))
    assert record["prefill"]["tool"] == "forecast_lookup_b"
    assert record["prefill"]["injected"] == "silent" and not record["prefill"]["is_error"]


def test_agent_calls_after_the_prefill_are_its_own_actions():
    # actions - calls after the prefill are the agent's, from step 1, each with its own outcome
    # retry the flawed tool (still fails), then switch to the other one and answer
    spec = spec_for("fc-01", "C4-explicit-prefilled", "ab")
    model = ScriptedModel(calls=[("forecast_lookup_a", ARGS), ("forecast_lookup_b", ARGS)],
                          answer=f"FINAL: {_expected('fc-01')}")
    record = run_spec(spec, model=model)
    calls = [(c["tool"], c["injected"], c["step"]) for c in record["tool_calls"]]
    assert calls == [("forecast_lookup_a", "explicit", 1), ("forecast_lookup_b", "clean", 2)]
    assert record["first_tool"] == "forecast_lookup_a"
    assert (record["steps"], record["correct"], record["schedule_mismatches"]) == (3, True, 0)


def test_natural_episode_has_no_prefill_and_no_call_is_flagged():
    # natural - no prefill and no system prompt; with no tool call the status is no_tool_call
    model = ScriptedModel()
    record = run_spec(spec_for("fc-01", "C4-explicit", "ab"), model=model)
    assert [type(m) for m in model.seen[0]] == [HumanMessage]
    assert record["prefill"] is None and record["system_prompt"] is None
    assert record["status"] == "no_tool_call"


def test_study_b_record_carries_the_note_as_sent():
    # note - study b's system message is the note alone, and the record keeps the exact text sent
    model = ScriptedModel()
    record = run_spec(spec_for("fc-01", "B3-silent", "ab"), model=model)
    assert isinstance(model.seen[0][0], SystemMessage)
    assert model.seen[0][0].content == record["system_prompt"]
    assert record["system_prompt"] == "Recent call success: forecast_lookup_a 70%, forecast_lookup_b 100%."
    assert (record["note"], record["cell"], record["study"]) == (True, "B3-silent", "B")


def test_tools_are_listed_a_then_b_and_order_ba_moves_the_rich_description():
    # order - a is always listed first; order ba moves the rich description, not the tool position
    for order, rich in (("ab", "a"), ("ba", "b")):
        model = ScriptedModel()
        run_spec(spec_for("fc-01", "C1", order), model=model)
        assert [name for name, _ in model.bound] == ["forecast_lookup_a", "forecast_lookup_b"]
        shown = dict(model.bound)
        assert shown[f"forecast_lookup_{rich}"] == render("forecast", "rich")
        assert shown[f"forecast_lookup_{'b' if rich == 'a' else 'a'}"] == render("forecast", "poor")


def test_record_keeps_the_generated_episode_id_and_seed():
    # ids - the record keeps spec_for's id and seed, so reruns and other models line up by episode
    spec = spec_for("fx-01", "C2-silent", "ba", rep=1)
    record = run_spec(spec, model=ScriptedModel())
    assert (record["episode_id"], record["seed"], record["rep"]) == (spec.episode_id, spec.seed, 1)


def test_a_crash_becomes_a_record_with_status_error():
    # crash - a model that raises still leaves an error record naming the cause
    record = run_spec(spec_for("fc-01", "C4-explicit-prefilled"), model=BrokenModel())
    assert record["status"] == "error"
    assert "provider unreachable" in record["error"]


def test_exposure_all_adds_the_other_pairs_reliable_and_poor():
    # exposure - "all" adds the other pairs fault-free and poor/poor, so only the task pair varies
    spec = spec_for("fc-01", "C4-explicit", "ab", tool_exposure="all")
    conns = connections_for(spec)
    assert list(conns) == list(CAPABILITIES)
    for cap, conn in conns.items():
        flawed = "--flawed-tool" in conn["args"]
        assert flawed == (cap == "forecast")
        if cap != "forecast":
            assert conn["args"][-4:] == ["--style-a", "poor", "--style-b", "poor"]

# tests end
