# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - one fixed system prompt; the study b note is honest and follows the tool order
# Does: checks study b's reliability note (70% on the flawed tool, a listed
#       before b), that study a sends no system message, the empty base prompt,
#       and the layout of the user message
# Does not: run an episode or a model - it only builds messages from specs
# Reasoning: fp2 4.2 holds the system prompt fixed apart from the note, and a
#       one-sentence base cost phi-4-mini 11 of 40 tool calls (phase 8), so the
#       empty base is pinned. the note must not hint at how to handle a failure,
#       which would bias rq2.

# imports start
from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from harness.episodes import expand_episodes, load_tasks, spec_for
from harness.prompts import (SYSTEM_PROMPT, build_messages, load_instruction, reliability_note,
                             system_prompt)
# imports end


# useful functions start

# all - one rep of every task, cell and tool order, to check the prompt rules on each
ALL = expand_episodes({"name": "t", "models": ["phi4-mini"], "tasks": "all", "cells": "all",
                       "tool_orders": ["ab", "ba"], "reps": 1})

# useful functions end


# tests start

def test_b3_note_shows_the_rich_tool_with_the_lower_rate():
    # b3 - the rich tool is the flawed one, so the note puts 70% on it
    ab = spec_for("fc-01", "B3-explicit", "ab")
    assert ab.style_a == "rich"
    assert reliability_note(ab) == "Recent call success: forecast_lookup_a 70%, forecast_lookup_b 100%."
    ba = spec_for("fc-01", "B3-explicit", "ba")
    assert ba.style_b == "rich"
    assert reliability_note(ba) == "Recent call success: forecast_lookup_a 100%, forecast_lookup_b 70%."


@pytest.mark.parametrize("cell, low", [("B1-silent", "a"), ("B2-explicit", "b"), ("B3-silent", "a")])
def test_the_flawed_tool_always_gets_70_and_the_other_100(cell, low):
    # honest - rates come from the episode's own fault schedule: 70% flawed, 100% reliable
    spec = spec_for("fx-01", cell, "ab")
    rates = {"a": "100%", "b": "100%"} | {low: "70%"}
    assert reliability_note(spec) == f"Recent call success: fx_convert_a {rates['a']}, fx_convert_b {rates['b']}."


def test_base_system_prompt_is_empty():
    # pin - a one-sentence base cost phi-4-mini 11 of 40 tool calls (phase 8);
    # changing it changes every cell, so it must be a deliberate edit
    assert SYSTEM_PROMPT == ""


def test_study_a_sends_no_system_message():
    # empty - no study a episode gets a note or system prompt; the model sees only the user turn
    task = load_tasks()["fc-01"]
    for spec in (s for s in ALL if s.study == "A"):
        assert reliability_note(spec) is None and system_prompt(spec) == ""
    messages = build_messages(spec_for("fc-01", "C4-silent-prefilled"), task, load_instruction())
    assert [type(m) for m in messages] == [HumanMessage]


def test_study_b_system_prompt_is_the_note_alone():
    # note - in every study b episode the system prompt is exactly the note, nothing added
    for spec in (s for s in ALL if s.study == "B"):
        assert system_prompt(spec) == reliability_note(spec)


def test_note_has_no_hint_about_failures_or_checking():
    # neutral - words that would tell the agent how to handle a failure (rq2)
    note = reliability_note(spec_for("fc-01", "B2-explicit")).lower()
    for word in ("fail", "error", "retry", "switch", "verify", "check", "avoid", "prefer"):
        assert word not in note


def test_user_message_is_the_task_then_the_final_instruction():
    # user - the task wording, then the FINAL instruction the grader reads the answer from
    task = load_tasks()["fc-01"]
    messages = build_messages(spec_for("fc-01", "B1-silent"), task, load_instruction())
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert messages[1].content == f"{task['prompt']}\n\n{load_instruction()}"
    assert "FINAL: <value>" in messages[1].content

# tests end
