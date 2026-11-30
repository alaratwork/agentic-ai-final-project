# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - the response cache keys on all the model sees and replays episodes exactly
# Does: checks that the key changes with seed, settings, model, local build, tool
#       description and tool result, and ignores run ids and provider metadata; that a
#       saved reply round-trips, a hit costs nothing, a reply the provider broke off is
#       never kept, and a whole episode replays with no model call
# Does not: reach a real model - ScriptedModel from tests/fakes.py counts every call
#       that gets past the cache
# Reasoning: the description is the manipulated variable, so two cells that differ
#       only in it must never share a reply; and ollama reruns are not bit-exact, so
#       exact replays come only from here. the live dev replay took 125/125 model calls
#       from the cache with identical outcomes.

# imports start
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from harness.cache import CachedChatModel, ResponseCache, cache_key
from harness.capabilities import CAPABILITIES
from harness.episodes import load_tasks, spec_for
from harness.runner import run_spec
from tests.fakes import ScriptedModel
# imports end


# useful functions start

BASE = {"model": "phi4-mini", "provider": "ollama", "backend_model": "phi4-mini-tools:latest",
        "settings": {"temperature": 0.5, "top_p": 1.0, "num_ctx": 8192}, "seed": 7}
TOOLS = [{"type": "function", "function": {"name": "t_a", "description": "poor text"}}]
MESSAGES = [HumanMessage("question?"),
            AIMessage(content="", tool_calls=[{"name": "t_a", "args": {"x": 1}, "id": "c0", "type": "tool_call"}]),
            ToolMessage(content="503", tool_call_id="c0", status="error")]
ARGS = load_tasks()["fc-01"]["args"]


def _expected(task_id: str) -> str:
    # oracle - the right answer from the world data, so the replayed episode can be
    # checked as correct and not only as equal
    task = load_tasks()[task_id]
    cap = CAPABILITIES[task["capability"]]()
    return str(cap.answer(cap.lookup(**task["args"]), task["field"]))

# useful functions end


# tests start

def test_same_request_gives_the_same_key():
    # stable - copies of the same request hash alike, or a saved reply is never found
    assert cache_key(BASE, TOOLS, MESSAGES) == cache_key(dict(BASE), list(TOOLS), list(MESSAGES))


def test_key_changes_with_seed_settings_model_tools_and_messages():
    # change - seed, settings, model, local build, description, tool result and its
    # error status each give a new key, all different from each other
    key = cache_key(BASE, TOOLS, MESSAGES)
    changed = [
        cache_key(BASE | {"seed": 8}, TOOLS, MESSAGES),
        cache_key(BASE | {"settings": {**BASE["settings"], "temperature": 0.0}}, TOOLS, MESSAGES),
        cache_key(BASE | {"model": "other"}, TOOLS, MESSAGES),
        cache_key(BASE | {"backend_model": "rebuilt"}, TOOLS, MESSAGES),
        # the manipulated variable: same messages, different description
        cache_key(BASE, [{"type": "function", "function": {"name": "t_a", "description": "rich text"}}], MESSAGES),
        cache_key(BASE, TOOLS, MESSAGES[:2] + [ToolMessage(content="ok", tool_call_id="c0")]),
        cache_key(BASE, TOOLS, MESSAGES[:2] + [ToolMessage(content="503", tool_call_id="c0", status="success")]),
    ]
    assert key not in changed and len(set(changed)) == len(changed)


def test_key_ignores_provider_metadata_and_message_ids():
    # noise - a run id or a provider timestamp differs on every call, so it must not
    # stop a replay from hitting
    noisy = [MESSAGES[0], AIMessage(content="", id="run-123", tool_calls=MESSAGES[1].tool_calls,
                                    response_metadata={"created_at": "2026-11-29T01:02:03"}), MESSAGES[2]]
    assert cache_key(BASE, TOOLS, noisy) == cache_key(BASE, TOOLS, MESSAGES)


def test_store_round_trips_a_reply_with_tool_calls_and_tokens(tmp_path):
    # store - a saved tool-call reply comes back equal, tokens included, and the atomic
    # write leaves no temp file behind
    store = ResponseCache(tmp_path)
    reply = AIMessage(content="", tool_calls=MESSAGES[1].tool_calls,
                      usage_metadata={"input_tokens": 9, "output_tokens": 2, "total_tokens": 11})
    assert store.get("phi4-mini", "ab" * 32) is None
    store.put("phi4-mini", "ab" * 32, reply)
    assert store.get("phi4-mini", "ab" * 32) == reply
    assert list(tmp_path.rglob("*.tmp")) == []


def test_wrapper_asks_once_then_answers_from_the_cache(tmp_path):
    # hit - a second wrapper on the same store answers from disk with the same text and
    # tokens; the real model is asked once
    store = ResponseCache(tmp_path)
    inner = ScriptedModel()
    first = CachedChatModel(inner=inner, store=store, key_base=BASE)
    reply1 = first.invoke([HumanMessage("question?")])
    again = CachedChatModel(inner=inner, store=store, key_base=BASE)
    reply2 = again.invoke([HumanMessage("question?")])
    assert len(inner.seen) == 1                      # the real model was asked once
    assert reply2.content == reply1.content and reply2.usage_metadata == reply1.usage_metadata
    assert (first.stats["misses"], again.stats["hits"]) == (1, 1)


def test_different_descriptions_do_not_share_a_reply(tmp_path):
    # describe - the bound tools are part of the key, so the same question with two
    # differently described tools gets two model calls, never one shared reply
    @tool
    def lookup_poor(x: int) -> str:
        """poor text"""
        return str(x)

    @tool
    def lookup_rich(x: int) -> str:
        """rich text, longer and structured"""
        return str(x)

    store, inner = ResponseCache(tmp_path), ScriptedModel()
    for t in (lookup_poor, lookup_rich):
        CachedChatModel(inner=inner, store=store, key_base=BASE).bind_tools([t]).invoke([HumanMessage("q")])
    assert len(inner.seen) == 2


def test_new_spend_is_counted_and_cache_hits_are_free(tmp_path):
    # spend - a miss counts the provider's cost and a hit counts $0, so the budget guard
    # sees only new spend
    store = ResponseCache(tmp_path)
    paid = BASE | {"provider": "openrouter"}
    inner = ScriptedModel(response_metadata={"token_usage": {"cost": 0.0015}})
    first = CachedChatModel(inner=inner, store=store, key_base=paid)
    first.invoke([HumanMessage("q")])
    again = CachedChatModel(inner=inner, store=store, key_base=paid)
    again.invoke([HumanMessage("q")])
    assert first.stats["new_cost"] == 0.0015 and again.stats["new_cost"] == 0.0


def test_a_reply_the_provider_broke_off_is_never_saved_or_reused(tmp_path):
    # broken - a reply cut off by the provider (finish_reason error) is not kept, so a
    # retry asks again instead of replaying the fragment
    store = ResponseCache(tmp_path)
    broken = CachedChatModel(inner=ScriptedModel(response_metadata={"finish_reason": "error"}),
                             store=store, key_base=BASE)
    broken.invoke([HumanMessage("q")])
    assert broken.stats["misses"] == 1 and list(tmp_path.rglob("*.json")) == []    # not saved
    # an old broken copy already on disk (saved before this rule) is not reused;
    # the provider is asked again and the good reply takes its place
    key = cache_key(BASE, [], [HumanMessage("q")])
    store.put("phi4-mini", key, AIMessage(content="FINAL: 19", response_metadata={"finish_reason": "error"}))
    good = ScriptedModel(response_metadata={"finish_reason": "stop"})
    again = CachedChatModel(inner=good, store=store, key_base=BASE)
    again.invoke([HumanMessage("q")])
    assert len(good.seen) == 1 and (again.stats["hits"], again.stats["misses"]) == (0, 1)
    assert store.get("phi4-mini", key).response_metadata["finish_reason"] == "stop"


def test_whole_episode_replays_from_the_cache_with_no_model_calls(tmp_path):
    # replay - a second run of the same episode makes no model call and gives the same
    # record and tool calls, so grading fixes can rerun without new api calls
    store = ResponseCache(tmp_path)
    spec = spec_for("fc-01", "C3-explicit", "ab")
    script = {"calls": [("forecast_lookup_a", ARGS)], "answer": f"FINAL: {_expected('fc-01')}"}
    live = ScriptedModel(**script)
    first = run_spec(spec, model=live, store=store)
    replay_model = ScriptedModel(**script)
    second = run_spec(spec, model=replay_model, store=store)
    assert len(live.seen) == 2 and replay_model.seen == []
    assert (first["cache_hits"], first["cache_misses"]) == (0, 2)
    assert (second["cache_hits"], second["cache_misses"]) == (2, 0)
    same = ("final_text", "final_answer", "correct", "status", "steps", "tokens_in", "tokens_out", "cost")
    assert {k: first[k] for k in same} == {k: second[k] for k in same}
    calls = lambda r: [(c["tool"], c["args"], c["result"], c["injected"]) for c in r["tool_calls"]]
    assert calls(first) == calls(second) and first["correct"]

# tests end
