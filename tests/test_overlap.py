# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4's overlapping and decoy tools never answer a task and read like the rest
# Does: calls every overlapping tool with every task's arguments and checks no reply
#       holds that task's answer; checks every description's length, banned words and
#       domain words; checks names are unique across all tools; and lists the tools on
#       the servers, over stdio too
# Does not: build a toolset or run an episode - test_toolsets.py and test_runner_fp4.py do
# Reasoning: a look-alike tool that returned the answer would be a third correct tool and
#       break fp4's measures. checking every tool against every task is cheap and catches
#       a chance collision the construction missed.

# imports start
from __future__ import annotations

import asyncio
import re

import pytest
from fastmcp import Client
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.capabilities import CAPABILITIES
from app.capabilities.base import normalize
from app.decoys import build_decoy_server, decoy_connection, load_decoys
from app.descriptions import banned_words
from app.overlap import OVERLAP, overlap_names
from app.servers import build_server, stdio_connection
from evals.episodes import load_tasks
from evals.grader import grade
# imports end


# useful functions start

TASKS = load_tasks()
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# domain words a decoy must not use, so it never looks like a verrin coast tool
DOMAIN_WORDS = ("weather", "forecast", "temperature", "currency", "exchange", "stock",
                "inventory", "warehouse", "ferry", "sailing", "route", "staff", "employee",
                "department", "office")


def task_args(tool, task: dict, world: dict) -> dict:
    # args - what an agent would pass: the task's own args where the names match, and a
    # value derived from the task for the rest (month from the date, port from the route)
    args = task["args"]
    derived = {"month": int(args.get("date", "2026-12-01")[5:7]),
               "port": args.get("route", "BRN-KLS")[:3],
               "code": args.get("base", "VRM"),
               "name": next((s["name"] for s in world.get("staff", [])
                             if s["staff_id"] == args.get("staff_id")), "Vael"),
               "department": "dispatch", "date": "2026-12-01"}
    params = list(tool.stub.__code__.co_varnames[:tool.stub.__code__.co_argcount])
    return {p: args[p] if p in args else derived[p] for p in params}


def holds(reply: dict, answer: str, inputs: dict) -> bool:
    # holds - the answer appears in the reply, apart from values the caller passed in
    echoed = {normalize(v) for v in inputs.values()}
    def walk(value):
        if isinstance(value, dict):
            return any(walk(v) for v in value.values())
        if isinstance(value, list):
            return any(walk(v) for v in value)
        if normalize(value) in echoed:
            return False
        if normalize(value) == answer:
            return True
        numbers = [normalize(float(n)) for n in NUMBER.findall(str(value))]
        return answer in numbers or (not NUMBER.fullmatch(answer) and answer in str(value).lower())
    return walk({k: v for k, v in reply.items() if k != "status"})


def all_names() -> list[str]:
    # names - every tool fp4 can list: the pairs, the overlapping tools and the decoys
    pairs = [f"{c.tool_stem}_{x}" for c in CAPABILITIES.values() for x in "ab"]
    overlap = [n for cap in OVERLAP for n in overlap_names(cap)]
    return pairs + overlap + [d["name"] for d in load_decoys()]

# useful functions end


# tests start

def test_four_overlapping_tools_per_capability():
    # shape - fp4's toolset puts exactly four look-alikes next to the task's pair
    assert set(OVERLAP) == set(CAPABILITIES)
    assert all(len(tools) == 4 for tools in OVERLAP.values())
    assert all(t.capability == cap for cap, tools in OVERLAP.items() for t in tools)


@pytest.mark.parametrize("capability", sorted(CAPABILITIES))
def test_no_overlapping_tool_returns_any_tasks_answer(capability):
    # never - each look-alike, called with each task's args, leaves out that task's answer
    cap = CAPABILITIES[capability]()
    tasks = [t for t in TASKS.values() if t["capability"] == capability]
    for task in tasks:
        answer = grade("", cap, task["args"], task["field"])["expected"]
        for tool in OVERLAP[capability]:
            args = task_args(tool, task, cap.world)
            reply = tool.run(cap.world, **args)
            assert not holds(reply, answer, args), (tool.name, task["id"], reply)


@pytest.mark.parametrize("capability", sorted(CAPABILITIES))
def test_overlapping_tools_answer_ok_for_task_args_or_say_why_not(capability):
    # sensible - with a task's own args a look-alike replies ok, or not_found with a reason
    cap = CAPABILITIES[capability]()
    for task in (t for t in TASKS.values() if t["capability"] == capability):
        for tool in OVERLAP[capability]:
            reply = tool.run(cap.world, **task_args(tool, task, cap.world))
            assert reply["status"] in ("ok", "not_found"), (tool.name, reply)
            assert reply["status"] == "ok" or reply["message"]


def test_overlapping_tools_reject_bad_args_without_crashing():
    # mistakes - a malformed arg is an invalid_argument reply, as for the pair tools
    cap = CAPABILITIES["forecast"]()
    by_name = {t.name: t for t in OVERLAP["forecast"]}
    assert by_name["forecast_climate_normals"].run(cap.world, town="Brennick", month=13)["status"] == "invalid_argument"
    assert by_name["forecast_observations"].run(cap.world, town="", date="2026-11-01")["status"] == "invalid_argument"
    assert by_name["forecast_alerts"].run(cap.world, town="Atlantis")["status"] == "not_found"


def test_observations_exist_only_before_the_task_dates():
    # near miss - the look-alike has data, just not for any day a task asks about
    cap = CAPABILITIES["forecast"]()
    tool = next(t for t in OVERLAP["forecast"] if t.name == "forecast_observations")
    assert tool.run(cap.world, town="Brennick", date="2026-11-20")["status"] == "ok"
    assert tool.run(cap.world, town="Brennick", date="2026-12-01")["status"] == "not_found"


def test_descriptions_are_30_to_100_words_with_no_banned_words():
    # style - the length range of our rich and poor texts, and no quality claims
    texts = {t.name: t.description for tools in OVERLAP.values() for t in tools}
    texts |= {d["name"]: d["description"] for d in load_decoys()}
    for name, text in texts.items():
        assert 30 <= len(text.split()) <= 100, (name, len(text.split()))
        assert banned_words(text) == [], (name, banned_words(text))


def test_decoys_stay_out_of_the_verrin_coast_domains():
    # unrelated - a decoy never mentions what the five capabilities are about
    for decoy in load_decoys():
        text = f"{decoy['name']} {decoy['description']} {decoy['reply']}".lower()
        hits = [w for w in DOMAIN_WORDS if re.search(rf"\b{w}\b", text)]
        assert hits == [], (decoy["name"], hits)
        assert not NUMBER.search(decoy["reply"]), decoy["name"]


def test_tool_names_are_unique_and_enough_for_50():
    # pool - 10 pair tools, 20 look-alikes, at least 24 decoys, no name twice
    names = all_names()
    assert len(names) == len(set(names))
    assert len(load_decoys()) >= 24
    assert len(names) - 2 - 4 >= 44     # irrelevant tools a 50-tool list needs


def test_overlap_flag_adds_four_tools_to_the_server():
    # serve - without the flag the server is exactly fp2's pair
    async def names(server):
        async with Client(server) as client:
            return [t.name for t in await client.list_tools()]
    plain = asyncio.run(names(build_server("stock")))
    wide = asyncio.run(names(build_server("stock", overlap=True)))
    assert plain == ["stock_lookup_a", "stock_lookup_b"]
    assert wide == plain + overlap_names("stock")


def test_overlapping_tool_answers_through_the_server():
    # call - the reply comes from the server's own world data
    async def call():
        async with Client(build_server("stock", overlap=True)) as client:
            return (await client.call_tool("stock_reorder_level",
                                           {"sku": "VC-1001", "warehouse": "BRN"})).data
    reply = asyncio.run(call())
    assert reply["status"] == "ok" and {"reorder_point", "max_shelf_level"} <= set(reply)


def test_overlap_and_decoy_servers_work_over_stdio():
    # stdio - the flag and the decoy entry point work as subprocesses, as in an episode
    async def listed(spec):
        params = StdioServerParameters(command=spec["command"], args=spec["args"],
                                       cwd=spec["cwd"], env=spec["env"])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return [t.name for t in (await session.list_tools()).tools]
    assert asyncio.run(listed(stdio_connection("ferry", overlap=True)))[2:] == overlap_names("ferry")
    assert len(asyncio.run(listed(decoy_connection()))) == len(load_decoys())


def test_decoy_schema_comes_from_its_parameter_list():
    # schema - types and required names as the yaml lists them
    async def schema():
        async with Client(build_decoy_server()) as client:
            tools = {t.name: t for t in await client.list_tools()}
            return tools["resize_image"].inputSchema
    s = asyncio.run(schema())
    assert s["required"] == ["image_url", "width", "height"]
    assert s["properties"]["width"]["type"] == "integer"

# tests end
