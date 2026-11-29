# file:     harness/runner.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  run one episode spec end to end - servers, prompt, prefill, agent, grade, record
# updated:  2026-11-29

# run_spec() is the one path every episode takes: scripts/run_one.py calls it
# for a single episode, and phase 9's run_experiment.py calls it in a loop
# with the cache, resume and budget guard around it.

from __future__ import annotations

import asyncio
import time

from langchain_core.language_models import BaseChatModel

from harness.agent import run_episode
from harness.capabilities import CAPABILITIES
from harness.episodes import EpisodeSpec, load_tasks
from harness.faults import annotate_outcomes
from harness.grader import grade
from harness.logger import build_record
from harness.models import MODELS, get_chat_model, model_info
from harness.prefill import prefill_call
from harness.prompts import build_messages, load_instruction, system_prompt
from harness.servers import stdio_connection


def connections_for(spec: EpisodeSpec) -> dict[str, dict]:
    # servers - the task's pair carries the condition (styles and fault schedule);
    # with tool_exposure "all", the other four pairs are added, reliable and poor/poor
    task_pair = stdio_connection(spec.capability, spec.schedule_params(), spec.styles)
    if spec.tool_exposure == "task_pairs":
        return {spec.capability: task_pair}
    return {cap: task_pair if cap == spec.capability else stdio_connection(cap)
            for cap in CAPABILITIES}


def record_spec(spec: EpisodeSpec, sent_prompt: str | None) -> dict:
    # shape - the spec as the logger reads it
    fault = {"flawed_tool": spec.flawed_tool, "flaw_type": spec.flaw_type, "mode": spec.episode_type}
    return {**spec.to_dict(), "styles": spec.styles, "fault": fault, "system_prompt": sent_prompt}


def describe_error(exc: BaseException) -> str:
    # unwrap - the mcp client runs inside a task group, so a provider error
    # arrives wrapped in an ExceptionGroup; log the real cause, not the wrapper
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(describe_error(e) for e in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


def run_spec(spec: EpisodeSpec, model: BaseChatModel | None = None, info: dict | None = None,
             tasks: dict | None = None, instruction: str | None = None) -> dict:
    """run one episode and return its record; any failure becomes a record with status "error".
    model and info are for tests; by default they come from harness.models."""
    task = (tasks or load_tasks())[spec.task_id]
    cap = CAPABILITIES[spec.capability]()
    messages = build_messages(spec, task, instruction or load_instruction())
    prefill = prefill_call(spec, task)
    info = info or {"model": spec.model, "settings": {},
                    "provider": MODELS.get(spec.model, {}).get("backend", "unknown")}
    result = graded = error = None
    mismatches = 0
    start = time.perf_counter()
    try:
        if model is None:
            info = model_info(spec.model)
            model = get_chat_model(spec.model, seed=spec.seed)
        result = asyncio.run(run_episode(model, connections_for(spec), messages, prefill=prefill))
        graded = grade(result["final_text"], cap, task["args"], task["field"])
        # replay - the prefilled call went through the schedule too, so it comes first
        calls = ([result["prefill"]] if result["prefill"] else []) + result["tool_log"]
        mismatches = annotate_outcomes(spec.schedule_params(), calls)
    except Exception as exc:  # noqa: BLE001 - every failure is data
        error = describe_error(exc)
    wall = time.perf_counter() - start
    # prompt - logged as sent; None when no system message was sent (study a)
    sent = system_prompt(spec) or None
    return build_record(record_spec(spec, sent), info, result, graded, wall, error, mismatches)
