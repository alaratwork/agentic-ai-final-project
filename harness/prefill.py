# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONDITION layer - the first, already-failed call of a prefilled episode
# Does: names the call a prefilled episode starts with (the flawed tool, the
#       task's args, a fixed id), turns it and its result into the turn the model
#       sees as its own, and spots that turn again later
# Does not: make the call - agent.run_episode sends it through the episode's own
#       mcp session - or choose its outcome, which the server's schedule does
# Reasoning: the fixed id call_prefill_1 lets the runner leave the turn out of
#       reply counts and cost; counted, every paid prefilled episode would have
#       logged an unknown cost and stopped the budget guard (phase 11).
#
# prefilled episodes start with the agent's first call already made to the
# flawed tool and its failure already returned (fp2 4.7), so every model faces
# the identical failure. the harness makes that call through the episode's own
# mcp session (agent.run_episode), so the result is exactly what a real failed
# call returns: the 503 text with error status, or the perturbed json. it then
# enters the history as the model's own turn. langchain turns these messages
# into each provider's format.
#
# the prefilled call is not an agent action: it is logged as "prefill", not in
# tool_calls, and does not count as a step (switch@2 counts agent actions only).

# imports start
from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from harness.episodes import EpisodeSpec
# imports end

# useful functions start

PREFILL_ID = "call_prefill_1"


def prefill_call(spec: EpisodeSpec, task: dict) -> dict | None:
    # call - the flawed tool with the args the task needs; none for natural episodes
    if spec.episode_type != "prefilled":
        return None
    return {"name": spec.flawed_tool, "args": dict(task["args"]), "id": PREFILL_ID}


def prefill_messages(call: dict, result: ToolMessage) -> list:
    # turn - an assistant message holding only the tool call, then its result
    request = AIMessage(content="", tool_calls=[{**call, "type": "tool_call"}])
    return [request, result]


def is_prefill_message(message) -> bool:
    # spot - the harness-made assistant turn, so it is never counted as a model
    # reply (it has no tokens, no cost and no provider)
    calls = getattr(message, "tool_calls", None) or []
    return any(c.get("id") == PREFILL_ID for c in calls)

# useful functions end
