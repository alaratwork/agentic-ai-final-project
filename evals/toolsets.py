# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONDITION layer - builds an episode's tool list: which tools, in which order, from which server
# Does: puts the task's two tools at the slots the layout names, fills the other slots
#       with the task capability's four overlapping tools and irrelevant tools drawn
#       from a fixed pool, gives the other capabilities' pair tools a balanced rich or
#       poor description, and says which servers an episode has to start
# Does not: start a server or run anything - runner.py turns these specs into
#       connections, and the agent binds the tools in exactly this order
# Reasoning: every choice comes from the episode id through the shared hash, so a toolset
#       is the same on every model and every rerun, and differs between episodes. the
#       letters are set by the layout (episodes.letter_order), so a slot is never tied to
#       a letter (docs/fp4_design.md, "How a toolset is built").

# imports start
from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from app.capabilities import CAPABILITIES
from app.capabilities.base import stable_int
from app.decoys import decoy_names
from app.overlap import overlap_names

if TYPE_CHECKING:
    from evals.episodes import EpisodeSpec
# imports end


# useful functions start

PAIR_SIZE = 2
OVERLAP_COUNT = 4      # look-alikes of the task's capability in every larger toolset
DECOYS = "decoys"      # server key of the decoy server


def pair_names(capability: str) -> tuple[str, str]:
    # pair - the task's two tools, a then b
    stem = CAPABILITIES[capability].tool_stem
    return f"{stem}_a", f"{stem}_b"


def roles(spec: EpisodeSpec) -> tuple[str, str]:
    # roles - role 1 is what conditions.yaml calls tool a (the rich tool in c1 and b3, the
    # flawed one in c2 and b1); order "ba" gives it to the tool named _b
    a, b = pair_names(spec.capability)
    return (a, b) if spec.tool_order == "ab" else (b, a)


def slot_numbers(n_tools: int, layout: str) -> tuple[int, int]:
    # slots - numbered from 1: first = 1, middle = ceil(n/2), last = n
    where = {"F": 1, "M": math.ceil(n_tools / 2), "L": n_tools}
    return where[layout[0]], where[layout[1]]


def irrelevant_pool(capability: str) -> list[str]:
    # pool - the other capabilities' pairs and look-alikes, then the decoys, in a fixed order
    others = [c for c in sorted(CAPABILITIES) if c != capability]
    return ([name for c in others for name in pair_names(c)]
            + [name for c in others for name in overlap_names(c)]
            + decoy_names())


def max_tools() -> int:
    # largest toolset - 2 relevant + 4 look-alikes + every irrelevant tool in the pool
    return PAIR_SIZE + OVERLAP_COUNT + len(irrelevant_pool(sorted(CAPABILITIES)[0]))


def tool_list(spec: EpisodeSpec) -> list[str]:
    """the tools the agent sees, in the order it sees them."""
    if spec.n_tools == PAIR_SIZE:
        # fp2 - the pair, listed a then b; single (fp4 e0) shows role 1 alone
        return [roles(spec)[0]] if spec.tool_exposure == "single" else list(pair_names(spec.capability))
    if not PAIR_SIZE + OVERLAP_COUNT <= spec.n_tools <= max_tools():
        raise ValueError(f"n_tools must be from {PAIR_SIZE + OVERLAP_COUNT} to {max_tools()}, "
                         f"got {spec.n_tools}")
    if spec.layout is None:
        raise ValueError(f"a toolset of {spec.n_tools} needs a layout")
    rng = random.Random(stable_int("toolset", spec.episode_id))
    # fill - the four look-alikes and a draw from the pool, shuffled into the free slots
    drawn = rng.sample(irrelevant_pool(spec.capability), spec.n_tools - PAIR_SIZE - OVERLAP_COUNT)
    fill = overlap_names(spec.capability) + drawn
    rng.shuffle(fill)
    slots: list[str | None] = [None] * spec.n_tools
    first, second = slot_numbers(spec.n_tools, spec.layout)
    slots[first - 1], slots[second - 1] = roles(spec)
    free = iter(fill)
    return [name if name else next(free) for name in slots]


def other_pair_styles(spec: EpisodeSpec, names: list[str]) -> dict[str, dict[str, str]]:
    # styles - the other capabilities' pair tools in the list get rich or poor by a seeded,
    # balanced draw (half each, a coin for an odd one out); unlisted ones stay poor
    listed = [n for c in CAPABILITIES if c != spec.capability for n in pair_names(c) if n in names]
    rng = random.Random(stable_int("styles", spec.episode_id))
    order = rng.sample(listed, len(listed))
    n_rich = len(listed) // 2 + (len(listed) % 2 and rng.random() < 0.5)
    rich = set(order[:n_rich])
    return {c: {x: "rich" if f"{CAPABILITIES[c].tool_stem}_{x}" in rich else "poor" for x in "ab"}
            for c in CAPABILITIES if c != spec.capability}


def servers_for(spec: EpisodeSpec) -> dict[str, dict]:
    """the servers an episode starts, as plain settings: capability (None for the decoy
    server), fault schedule, styles and whether to add the look-alikes. only servers that
    hold a listed tool start."""
    names = tool_list(spec)
    task = {"capability": spec.capability, "fault": spec.schedule_params(),
            "styles": spec.styles, "overlap": spec.n_tools > PAIR_SIZE}
    servers = {spec.capability: task}
    if spec.n_tools == PAIR_SIZE:
        return servers
    styles = other_pair_styles(spec, names)
    for c in sorted(CAPABILITIES):
        if c == spec.capability:
            continue
        own_pair = [n for n in pair_names(c) if n in names]
        own_overlap = [n for n in overlap_names(c) if n in names]
        if own_pair or own_overlap:
            servers[c] = {"capability": c, "fault": None, "styles": styles[c],
                          "overlap": bool(own_overlap)}
    if any(n in names for n in decoy_names()):
        servers[DECOYS] = {"capability": None, "fault": None, "styles": None, "overlap": False}
    return servers


def slot_of(names: list[str], tool: str) -> int | None:
    # slot - a tool's place in a listed toolset, from 1; None when it was not listed
    return names.index(tool) + 1 if tool in names else None


def kind_of(tool: str, capability: str) -> str:
    # kind - what a called tool was for the task: relevant, overlapping or irrelevant
    if tool in pair_names(capability):
        return "relevant"
    if tool in overlap_names(capability):
        return "overlapping"
    return "irrelevant"


# useful functions end
