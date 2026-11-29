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
from langchain_core.messages import AIMessage

from harness.agent import run_episode
from harness.budget import message_cost
from harness.cache import CachedChatModel, ResponseCache
from harness.capabilities import CAPABILITIES
from harness.episodes import EpisodeSpec, load_tasks
from harness.faults import annotate_outcomes
from harness.grader import grade
from harness.logger import build_record
from harness.models import MODELS, get_chat_model, model_info
from harness.prefill import prefill_call
from harness.prompts import build_messages, load_instruction, system_prompt
from harness.servers import stdio_connection

# timeout - wall-clock limit for one episode; past it the episode is logged with
# status "timeout" instead of stalling the run (added 2026-11-29, phase 9)
EPISODE_TIMEOUT_S = 300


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


def cache_base(spec: EpisodeSpec, info: dict) -> dict:
    # key - who answers and how: model, provider, exact local build, decoding, seed
    return {"model": spec.model, "provider": info["provider"],
            "backend_model": info.get("backend_model"), "settings": info["settings"],
            "seed": spec.seed}


def episode_cost(messages: list, provider: str) -> float | None:
    # cost - provider-reported cost of every reply in the episode; None if any is unknown
    costs = [message_cost(m, provider) for m in messages if isinstance(m, AIMessage)]
    return None if None in costs else round(sum(costs), 8)


def run_spec(spec: EpisodeSpec, model: BaseChatModel | None = None, info: dict | None = None,
             tasks: dict | None = None, instruction: str | None = None,
             store: ResponseCache | None = None, timeout: float = EPISODE_TIMEOUT_S) -> dict:
    """run one episode and return its record; any failure becomes a record with status "error".
    store is the response cache (none: always ask the model).
    model and info are for tests; by default they come from harness.models."""
    task = (tasks or load_tasks())[spec.task_id]
    cap = CAPABILITIES[spec.capability]()
    messages = build_messages(spec, task, instruction or load_instruction())
    prefill = prefill_call(spec, task)
    info = info or {"model": spec.model, "settings": {},
                    "provider": MODELS.get(spec.model, {}).get("backend", "unknown")}
    result = graded = error = cached = None
    mismatches, timed_out = 0, False
    start = time.perf_counter()
    try:
        if model is None:
            info = model_info(spec.model)
            model = get_chat_model(spec.model, seed=spec.seed)
        if store is not None:
            cached = model = CachedChatModel(inner=model, store=store, key_base=cache_base(spec, info))
        episode = run_episode(model, connections_for(spec), messages, prefill=prefill)
        result = asyncio.run(asyncio.wait_for(episode, timeout))
        result["cost"] = episode_cost(result["messages"], info["provider"])
        graded = grade(result["final_text"], cap, task["args"], task["field"])
        # replay - the prefilled call went through the schedule too, so it comes first
        calls = ([result["prefill"]] if result["prefill"] else []) + result["tool_log"]
        mismatches = annotate_outcomes(spec.schedule_params(), calls)
    except TimeoutError:
        timed_out, error = True, f"TimeoutError: episode passed {timeout:g} s"
    except Exception as exc:  # noqa: BLE001 - every failure is data
        error = describe_error(exc)
    wall = time.perf_counter() - start
    # prompt - logged as sent; None when no system message was sent (study a)
    sent = system_prompt(spec) or None
    record = build_record(record_spec(spec, sent), info, result, graded, wall, error, mismatches)
    if timed_out:
        record["status"] = "timeout"   # model behavior, so --retry-errors leaves it alone
    return record | cache_fields(cached, result, info["provider"])


def cache_fields(cached: CachedChatModel | None, result: dict | None, provider: str) -> dict:
    # cache - model calls served from the cache vs new, and the new spend the
    # budget guard counts (cache hits are free); kept even when the episode crashed
    if cached is not None:
        stats = cached.stats
        return {"cache_hits": stats["hits"], "cache_misses": stats["misses"],
                "cost_new": round(stats["new_cost"], 8), "cost_unknown": stats["unknown_cost"]}
    replies = [m for m in (result or {}).get("messages", []) if isinstance(m, AIMessage)]
    costs = [message_cost(m, provider) for m in replies]
    return {"cache_hits": 0, "cache_misses": len(replies),
            "cost_new": round(sum(c for c in costs if c is not None), 8),
            "cost_unknown": sum(c is None for c in costs)}
