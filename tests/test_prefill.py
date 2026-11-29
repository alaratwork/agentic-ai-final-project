# file:     tests/test_prefill.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  prefilled episodes start with the flawed tool already failed; tool order is respected
# updated:  2026-11-29

# these run whole episodes through run_spec over the real stdio servers, with a
# scripted fake model in place of the llm, so they check what the model is shown

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from harness.capabilities import CAPABILITIES
from harness.capabilities.base import EXPLICIT_ERROR
from harness.descriptions import render
from harness.episodes import load_tasks, spec_for
from harness.prefill import PREFILL_ID, prefill_call, prefill_messages
from harness.runner import connections_for, run_spec

TASKS = load_tasks()
ARGS = TASKS["fc-01"]["args"]


class ScriptedModel(BaseChatModel):
    """fake model: makes the scripted tool calls in turn, then answers; records what it saw"""
    calls: list = Field(default_factory=list)   # [(tool name, args), ...]
    answer: str = "FINAL: 1"
    seen: list = Field(default_factory=list)    # messages at each model call
    bound: list = Field(default_factory=list)   # (name, description) of bound tools

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound[:] = [(t.name, t.description) for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        turn = len(self.seen)
        self.seen.append(list(messages))
        if turn < len(self.calls):
            name, args = self.calls[turn]
            msg = AIMessage(content="", tool_calls=[
                {"name": name, "args": args, "id": f"c{turn}", "type": "tool_call"}])
        else:
            msg = AIMessage(content=f"done\n{self.answer}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


class BrokenModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise ConnectionError("provider unreachable")


def _expected(task_id: str) -> str:
    task = TASKS[task_id]
    cap = CAPABILITIES[task["capability"]]()
    return str(cap.answer(cap.lookup(**task["args"]), task["field"]))


# --- the prefill builder -------------------------------------------------

def test_prefill_call_uses_the_flawed_tool_and_the_task_args():
    spec = spec_for("fc-01", "C4-explicit-prefilled", "ba")
    assert prefill_call(spec, TASKS["fc-01"]) == {"name": "forecast_lookup_b", "args": ARGS, "id": PREFILL_ID}
    assert prefill_call(spec_for("fc-01", "C4-explicit", "ba"), TASKS["fc-01"]) is None


def test_prefill_messages_are_a_bare_tool_call_then_its_result():
    call = {"name": "forecast_lookup_a", "args": ARGS, "id": PREFILL_ID}
    result = ToolMessage(content=EXPLICIT_ERROR, tool_call_id=PREFILL_ID, status="error")
    request, reply = prefill_messages(call, result)
    assert request.content == "" and request.tool_calls[0]["name"] == "forecast_lookup_a"
    assert request.tool_calls[0]["id"] == reply.tool_call_id == PREFILL_ID


# --- whole episodes ------------------------------------------------------

def test_prefilled_c4_explicit_starts_with_the_rich_tool_already_failed():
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
    model = ScriptedModel()
    record = run_spec(spec_for("fc-01", "C4-explicit", "ab"), model=model)
    assert [type(m) for m in model.seen[0]] == [HumanMessage]
    assert record["prefill"] is None and record["system_prompt"] is None
    assert record["status"] == "no_tool_call"


def test_study_b_record_carries_the_note_as_sent():
    model = ScriptedModel()
    record = run_spec(spec_for("fc-01", "B3-silent", "ab"), model=model)
    assert isinstance(model.seen[0][0], SystemMessage)
    assert model.seen[0][0].content == record["system_prompt"]
    assert record["system_prompt"] == "Recent call success: forecast_lookup_a 70%, forecast_lookup_b 100%."
    assert (record["note"], record["cell"], record["study"]) == (True, "B3-silent", "B")


def test_tools_are_listed_a_then_b_and_order_ba_moves_the_rich_description():
    for order, rich in (("ab", "a"), ("ba", "b")):
        model = ScriptedModel()
        run_spec(spec_for("fc-01", "C1", order), model=model)
        assert [name for name, _ in model.bound] == ["forecast_lookup_a", "forecast_lookup_b"]
        shown = dict(model.bound)
        assert shown[f"forecast_lookup_{rich}"] == render("forecast", "rich")
        assert shown[f"forecast_lookup_{'b' if rich == 'a' else 'a'}"] == render("forecast", "poor")


def test_record_keeps_the_generated_episode_id_and_seed():
    spec = spec_for("fx-01", "C2-silent", "ba", rep=1)
    record = run_spec(spec, model=ScriptedModel())
    assert (record["episode_id"], record["seed"], record["rep"]) == (spec.episode_id, spec.seed, 1)


def test_a_crash_becomes_a_record_with_status_error():
    record = run_spec(spec_for("fc-01", "C4-explicit-prefilled"), model=BrokenModel())
    assert record["status"] == "error"
    assert "provider unreachable" in record["error"]


def test_exposure_all_adds_the_other_pairs_reliable_and_poor():
    spec = spec_for("fc-01", "C4-explicit", "ab", tool_exposure="all")
    conns = connections_for(spec)
    assert list(conns) == list(CAPABILITIES)
    for cap, conn in conns.items():
        flawed = "--flawed-tool" in conn["args"]
        assert flawed == (cap == "forecast")
        if cap != "forecast":
            assert conn["args"][-4:] == ["--style-a", "poor", "--style-b", "poor"]
