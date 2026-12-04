# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# RUNNER layer - runs one episode spec end to end: servers, prompt, prefill, agent, grade, record
# Does: builds a spec's server connections, messages and prefilled call, runs the agent
#       under a 300 s limit, grades the final reply, replays the fault schedule over every
#       call, and returns one record with cost and cache counts; a crash, provider error
#       or stuck request comes back as a record with status "error", not an exception
# Does not: write records, resume a run or check the budget - run_eval.py
#       does those around it
# Reasoning: the error rules come from the paid pilot: 3 qwen requests that hung with no
#       reply and 3 qwen replies cut off by the provider are errors to rerun, while a
#       timeout after a reply is model behavior and kept. closing the client here took the
#       "event loop is closed" tracebacks from 250 in the first paid run to 0.
#
# run_spec() is the one path every episode takes: run_app.py calls it
# for a single episode, and phase 9's run_eval.py calls it in a loop
# with the cache, resume and budget guard around it.

# imports start
from __future__ import annotations

import asyncio
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from app.agent import run_episode
from app.capabilities import CAPABILITIES
from app.faults import annotate_outcomes
from app.decoys import decoy_connection
from app.models import MODELS, get_chat_model, model_info
from app.servers import stdio_connection
from evals.budget import message_cost
from evals.cache import CachedChatModel, ResponseCache
from evals.episodes import EpisodeSpec, load_tasks
from evals.grader import grade
from evals.logger import build_record
from evals.prefill import is_prefill_message, prefill_call
from evals.prompts import build_messages, load_instruction, system_prompt
from evals.toolsets import PAIR_SIZE, servers_for, tool_list
# imports end


# useful functions start

# timeout - wall-clock limit for one episode; past it the episode is logged with
# status "timeout" instead of stalling the run (added 2026-11-29, phase 9)
EPISODE_TIMEOUT_S = 300


def connections_for(spec: EpisodeSpec) -> dict[str, dict]:
    # servers - the task's pair carries the condition (styles and fault schedule);
    # with tool_exposure "all", the other four pairs are added, reliable and poor/poor.
    # an fp4 toolset starts the servers its tool list needs (toolsets.servers_for)
    if spec.n_tools > PAIR_SIZE:
        return {key: decoy_connection() if s["capability"] is None else
                stdio_connection(s["capability"], s["fault"], s["styles"], overlap=s["overlap"])
                for key, s in servers_for(spec).items()}
    task_pair = stdio_connection(spec.capability, spec.schedule_params(), spec.styles)
    if spec.tool_exposure in ("task_pairs", "single"):
        return {spec.capability: task_pair}
    return {cap: task_pair if cap == spec.capability else stdio_connection(cap)
            for cap in CAPABILITIES}


def bound_order(spec: EpisodeSpec) -> list[str] | None:
    # order - fp4 toolsets and single-tool episodes bind a set list; fp2 episodes keep the
    # servers' own order (a then b), so their requests are byte-identical to before fp4
    if spec.n_tools > PAIR_SIZE or spec.tool_exposure == "single":
        return tool_list(spec)
    return None


def record_spec(spec: EpisodeSpec, sent_prompt: str | None) -> dict:
    # shape - the spec as the logger reads it, with the tools the agent was shown in order
    fault = {"flawed_tool": spec.flawed_tool, "flaw_type": spec.flaw_type, "mode": spec.episode_type}
    shown = tool_list(spec) if spec.tool_exposure != "all" else None
    return {**spec.to_dict(), "styles": spec.styles, "fault": fault, "system_prompt": sent_prompt,
            "tool_list": shown}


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


def model_replies(messages: list) -> list[AIMessage]:
    # replies - what the model itself said; the prefilled turn is the harness's
    return [m for m in messages if isinstance(m, AIMessage) and not is_prefill_message(m)]


def finish_reasons(messages: list) -> list[str | None]:
    # ended - why each model reply stopped: "stop", "tool_calls", "length" (hit the
    # output cap) or "error" (the provider cut it off); ollama calls it done_reason
    meta = [m.response_metadata or {} for m in model_replies(messages)]
    return [md.get("finish_reason") or md.get("done_reason") for md in meta]


# overflow - share of the context window a reported prompt may fill before we treat it as
# cut. ollama does not fail on an over-long prompt: it drops about half the window and
# reports the cut size. measured on 2026-12-04: a 50-tool prompt of about 4,300 tokens in a
# 4,096-token window came back as 2,050 input tokens and no tool call. fp4's largest prompt
# is about 4,300 tokens, far below 0.45 of phi-4-mini's 16,384
OVERFLOW_SHARE = 0.45


def overflowed(messages: list, settings: dict) -> bool:
    # overflow - a local model reported a prompt filling OVERFLOW_SHARE of its window or more,
    # which is what a cut prompt looks like; only models with a num_ctx (ollama)
    num_ctx = settings.get("num_ctx")
    if not num_ctx:
        return False
    limit = OVERFLOW_SHARE * num_ctx
    return any((m.usage_metadata or {}).get("input_tokens", 0) >= limit for m in model_replies(messages))


def episode_cost(messages: list, provider: str) -> float | None:
    # cost - provider-reported cost of every reply in the episode; None if any is unknown
    costs = [message_cost(m, provider) for m in model_replies(messages)]
    return None if None in costs else round(sum(costs), 8)


async def close_clients(model) -> None:
    # close - an openrouter model's http client belongs to this episode's event
    # loop, so it is closed here, before asyncio.run ends the loop. left to python's
    # cleanup, it was closed after the loop was gone and printed "event loop is
    # closed" errors (paid pilot, 2026-11-29). local models have no such client
    inner = getattr(model, "inner", model)          # CachedChatModel wraps the real model
    client = getattr(inner, "root_async_client", None)
    if client is not None:
        await client.close()


async def bounded(episode, timeout: float, close=None) -> dict:
    # limit - the whole episode gets `timeout` seconds; then the model's client is closed
    try:
        return await asyncio.wait_for(episode, timeout)
    finally:
        if close is not None:
            await close_clients(close)


def run_spec(spec: EpisodeSpec, model: BaseChatModel | None = None, info: dict | None = None,
             tasks: dict | None = None, instruction: str | None = None,
             store: ResponseCache | None = None, timeout: float = EPISODE_TIMEOUT_S) -> dict:
    """run one episode and return its record; any failure becomes a record with status "error".
    store is the response cache (none: always ask the model).
    model and info are for tests; by default they come from app.models."""
    # setup - outside the try: a spec naming an unknown task or capability raises here
    # instead of being logged as an episode
    task = (tasks or load_tasks())[spec.task_id]
    cap = CAPABILITIES[spec.capability]()
    messages = build_messages(spec, task, instruction or load_instruction())
    prefill = prefill_call(spec, task)
    info = info or {"model": spec.model, "settings": {},
                    "provider": MODELS.get(spec.model, {}).get("backend", "unknown")}
    result = graded = error = cached = None
    mismatches, timed_out = 0, False
    own_model = model is None       # a model built here is closed here; a passed-in one is the caller's
    start = time.perf_counter()
    try:
        if own_model:
            info = model_info(spec.model)
            model = get_chat_model(spec.model, seed=spec.seed)
        if store is not None:
            cached = model = CachedChatModel(inner=model, store=store, key_base=cache_base(spec, info))
        episode = run_episode(model, connections_for(spec), messages, prefill=prefill,
                              tool_order=bound_order(spec))
        result = asyncio.run(bounded(episode, timeout, model if own_model else None))
        result["cost"] = episode_cost(result["messages"], info["provider"])
        result["finish_reasons"] = finish_reasons(result["messages"])
        graded = grade(result["final_text"], cap, task["args"], task["field"])
        # replay - the prefilled call went through the schedule too, so it comes first
        calls = ([result["prefill"]] if result["prefill"] else []) + result["tool_log"]
        mismatches = annotate_outcomes(spec.schedule_params(), calls)
        if "error" in result["finish_reasons"]:
            # provider - a reply the provider broke off mid-generation is not the model's
            # answer, so the episode is an error (left out of rates, rerun by
            # --retry-errors). seen on 3 qwen episodes in the pilot, 2026-11-29
            error = "ProviderError: a reply ended with finish_reason 'error' (cut off by the provider)"
    except TimeoutError:
        timed_out, error = True, f"TimeoutError: episode passed {timeout:g} s"
    except Exception as exc:  # noqa: BLE001 - every failure is data
        error = describe_error(exc)
    wall = time.perf_counter() - start
    # prompt - logged as sent; None when no system message was sent (study a)
    sent = system_prompt(spec) or None
    record = build_record(record_spec(spec, sent), info, result, graded, wall, error, mismatches)
    if result and record["status"] not in ("error", "timeout") and overflowed(result["messages"],
                                                                             info["settings"]):
        # overflow - the model may have seen a cut prompt, so its behavior is not comparable
        record["status"] = "context_overflow"
    if timed_out:
        replies = cached.stats["hits"] + cached.stats["misses"] if cached else None
        if replies == 0:
            # stuck - not one model reply came back: a request that hung, not model
            # behavior, so it stays an "error" (--retry-errors reruns it, metrics
            # leave it out). seen on 3 qwen episodes in the paid pilot, 2026-11-29
            record["error"] = f"TimeoutError: no model reply within {timeout:g} s (stuck request)"
        else:
            record["status"] = "timeout"   # model behavior, so --retry-errors leaves it alone
    return record | cache_fields(cached, result, info["provider"])


def cache_fields(cached: CachedChatModel | None, result: dict | None, provider: str) -> dict:
    # cache - model calls served from the cache vs new, and the new spend the
    # budget guard counts (cache hits are free); kept even when the episode crashed
    if cached is not None:
        stats = cached.stats
        return {"cache_hits": stats["hits"], "cache_misses": stats["misses"],
                "cost_new": round(stats["new_cost"], 8), "cost_unknown": stats["unknown_cost"]}
    replies = model_replies((result or {}).get("messages", []))
    costs = [message_cost(m, provider) for m in replies]
    return {"cache_hits": 0, "cache_misses": len(replies),
            "cost_new": round(sum(c for c in costs if c is not None), 8),
            "cost_unknown": sum(c is None for c in costs)}

# useful functions end
