# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# AGENT layer - langgraph tool-calling loop (agent -> tools -> agent) over mcp stdio servers
# Does: runs one episode - one mcp session per server, the prefilled call if there is one,
#       then model call -> tool calls until the model answers or hits the step cap (10);
#       logs every tool call and gives the status (ok, step_cap, no_tool_call) and tokens
# Does not: choose the condition - runner.py hands it server connections that already
#       carry the descriptions and fault schedule - or grade and record the episode
# Reasoning: its own tool node, not langgraph's prebuilt one, so an injected 503 reaches
#       the model word for word and every call is logged. one session per server for the
#       whole episode, because the adapter's default starts a new server per call and
#       would reset the fault schedule's call counter. with tool_order (fp4) it binds
#       exactly those tools in that order, so the listing is the experiment's, not the
#       order the servers happened to start in.

# imports start
from __future__ import annotations

import json
import operator
import time
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from typing import Annotated, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
# imports end


# useful functions start

STEP_CAP = 10  # one step = one model call (fp2 4.2)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # appended, never replaced
    steps: int                                           # model calls so far
    tool_log: Annotated[list[dict], operator.add]        # one entry per tool call


# --- tool node ------------------------------------------------------------

def _text(content) -> str:
    # flatten - mcp results arrive as a list of text blocks; the model gets one string
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def _result_status(text: str, is_error: bool) -> str:
    # classify - "error" for mcp errors, else the capability's own status field
    if is_error:
        return "error"
    try:
        return json.loads(text).get("status", "unknown")
    except (json.JSONDecodeError, AttributeError):
        return "unknown"


async def _run_tool(by_name: dict[str, BaseTool], call: dict, step: int):
    # call - one tool, timed, with the result text passed through unchanged
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    tool = by_name.get(call["name"])
    if tool is None:
        # model mistake - a tool name that does not exist
        text, is_error = f"unknown tool '{call['name']}'", True
    else:
        # adapter returns a ToolMessage; injected 503s come back with status "error"
        reply = await tool.ainvoke({**call, "type": "tool_call"})
        text, is_error = _text(reply.content), reply.status == "error"
    entry = {
        "step": step,
        "tool": call["name"],
        "args": call["args"],
        "result": text,
        "is_error": is_error,
        "result_status": _result_status(text, is_error),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "timestamp": started,
    }
    message = ToolMessage(content=text, tool_call_id=call["id"], name=call["name"],
                          status="error" if is_error else "success")
    return message, entry


# --- graph ----------------------------------------------------------------

def build_graph(model: BaseChatModel, tools: list[BaseTool], step_cap: int = STEP_CAP):
    # wire - agent and tools take turns until route() ends it; by_name lets a made-up
    # tool name come back to the model as an error instead of crashing the episode
    bound = model.bind_tools(tools)
    by_name = {t.name: t for t in tools}

    async def agent_node(state: AgentState) -> dict:
        # think - one model call per step
        reply = await bound.ainvoke(state["messages"])
        return {"messages": [reply], "steps": state["steps"] + 1}

    async def tool_node(state: AgentState) -> dict:
        # act - run every tool call in the last reply, in order
        messages, log = [], []
        for call in state["messages"][-1].tool_calls:
            message, entry = await _run_tool(by_name, call, state["steps"])
            messages.append(message)
            log.append(entry)
        return {"messages": messages, "tool_log": log}

    def route(state: AgentState) -> str:
        # decide - answer ends the episode; tool calls continue until the step cap
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None) or state["steps"] >= step_cap:
            return END
        return "tools"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile()


def episode_status(state: AgentState, prefilled: bool = False) -> str:
    # status - still asking for tools at the end means the cap cut it off
    if getattr(state["messages"][-1], "tool_calls", None):
        return "step_cap"
    # status - no tool ever ran; every task needs one, so the answer cannot
    # come from a tool (phi-4-mini sometimes writes the call as plain text).
    # not for prefilled episodes: a tool already ran, and answering without
    # another call (e.g. from a silent wrong value) is the behavior rq2 measures
    if not state["tool_log"] and not prefilled:
        return "no_tool_call"
    return "ok"


def names_a_tool(text: str, tool_names: Sequence[str]) -> bool:
    # flag - the reply mentions a tool by name; with no_tool_call this marks a
    # call written as text rather than an answer given without trying
    return any(name in text for name in tool_names)


def token_usage(messages: list[AnyMessage]) -> tuple[int, int]:
    # sum - provider-reported tokens over every model reply
    used = [m.usage_metadata for m in messages if getattr(m, "usage_metadata", None)]
    return sum(u["input_tokens"] for u in used), sum(u["output_tokens"] for u in used)


# --- episode --------------------------------------------------------------

def prefill_messages(call: dict, result: ToolMessage) -> list:
    # turn - an assistant message holding only the tool call, then its result; it
    # lives here, not in evals/prefill.py, so the app never imports the evaluation
    request = AIMessage(content="", tool_calls=[{**call, "type": "tool_call"}])
    return [request, result]


def order_tools(tools: list[BaseTool], tool_order: Sequence[str] | None) -> list[BaseTool]:
    # order - the tools to bind, in the listed order; a name no server serves is a
    # harness error, never a quietly shorter list. None keeps the servers' own order
    if tool_order is None:
        return tools
    by_name = {t.name: t for t in tools}
    missing = [name for name in tool_order if name not in by_name]
    if missing:
        raise ValueError(f"the toolset lists tools no server serves: {missing}")
    return [by_name[name] for name in tool_order]


async def run_episode(model: BaseChatModel, connections: dict[str, dict],
                      messages: list[AnyMessage], step_cap: int = STEP_CAP,
                      prefill: dict | None = None, tool_order: Sequence[str] | None = None) -> dict:
    """run one episode with fresh servers; connections maps server name -> stdio spec.
    prefill is the already-failed first call {name, args, id} of a prefilled episode, else None.
    tool_order lists the tools to bind, in order (fp4); None binds every served tool."""
    client = MultiServerMCPClient(connections)
    prefill_entry = None
    async with AsyncExitStack() as stack:
        # open - one persistent session per server for the whole episode, so each
        # server sees every call in order (the fault schedule counts calls in phase 3)
        tools = []
        for name in connections:
            session = await stack.enter_async_context(client.session(name))
            tools += await load_mcp_tools(session)
        tools = order_tools(tools, tool_order)
        if prefill:
            # prefill - the harness makes the flawed call through this session, so
            # the result is exactly a real failure; it joins the history as the
            # model's own first turn, before the model is asked anything (step 0)
            reply, prefill_entry = await _run_tool({t.name: t for t in tools}, prefill, step=0)
            messages = [*messages, *prefill_messages(prefill, reply)]
        graph = build_graph(model, tools, step_cap)
        state = await graph.ainvoke(
            {"messages": messages, "steps": 0, "tool_log": []},
            {"recursion_limit": 2 * step_cap + 5},
        )
    status = episode_status(state, prefilled=prefill is not None)
    tokens_in, tokens_out = token_usage(state["messages"])
    # final - graded unless the cap cut the episode off mid-request
    final_text = "" if status == "step_cap" else _text(state["messages"][-1].content)
    return {
        "status": status,
        "steps": state["steps"],
        "tool_log": state["tool_log"],
        "prefill": prefill_entry,
        "messages": state["messages"],
        "final_text": final_text,
        "named_tool": names_a_tool(final_text, [t.name for t in tools]),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }

# useful functions end
