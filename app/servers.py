# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - one fastmcp server per capability, exposing tools a and b over stdio
# Does: builds the server for one capability with its a/b pair, each tool's
#       description style and the episode's fault schedule, and gives the stdio
#       spec a client uses to start it as `python -m app.servers`
# Does not: pick tools or run the agent (agent.py), schedule failures
#       (faults.py) or write descriptions (descriptions.py); it never prints,
#       because stdout carries the mcp protocol
# Reasoning: the server is its own process, so the schedule and styles travel as
#       command-line flags and the server rebuilds the same schedule the runner
#       later replays. its logs are muted since the client logs every call.
#       with --overlap (fp4) it also serves the capability's four overlapping tools
#       from app/overlap.py; they never fail.

# imports start
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fastmcp import FastMCP

from app.capabilities import CAPABILITIES
from app.capabilities.base import Outcome, register_pair
from app.descriptions import EQUAL, STYLES, describe_pair
from app.faults import FLAW_TYPES, MODES, FaultSchedule
from app.overlap import register_overlap
# imports end

# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]


def always_clean(tool_name: str) -> Outcome:
    # decide - phase 2 placeholder; phase 3 swaps in the seeded fault schedule
    return "clean"


def build_server(capability: str, styles: dict[str, str] | None = None,
                 decide=None, names: dict[str, str] | None = None,
                 overlap: bool = False) -> FastMCP:
    # build - one server holding the a/b pair for one capability;
    # styles says which tool gets the rich or poor description (default poor/poor).
    # overlap adds the capability's four overlapping tools (fp4)
    cap = CAPABILITIES[capability]()
    mcp = FastMCP(name=f"{capability}-server")
    register_pair(mcp, cap, describe_pair(capability, styles), decide or always_clean, names)
    if overlap:
        register_overlap(mcp, cap)
    return mcp


def stdio_connection(capability: str, fault: dict | None = None,
                     styles: dict[str, str] | None = None, overlap: bool = False) -> dict:
    # connect - how a client launches this server as a subprocess;
    # fault is FaultSchedule.params() and styles the a/b description styles,
    # both passed on as command-line flags.
    # server logs are muted because the client logs every call and result,
    # and tool exceptions still reach the client as error results
    args = ["-m", "app.servers", "--capability", capability]
    for key, value in (fault or {}).items():
        if value is not None:
            args += [f"--{key.replace('_', '-')}", str(value)]
    styles = styles or EQUAL
    args += ["--style-a", styles["a"], "--style-b", styles["b"]]
    if overlap:
        args.append("--overlap")
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": args,
        "cwd": str(REPO_ROOT),
        "env": {"FASTMCP_LOG_LEVEL": "CRITICAL"},
    }

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> None:
    # run - the subprocess entry point; with only --capability, a clean poor/poor pair
    parser = argparse.ArgumentParser(description="serve one capability's a/b tools over stdio")
    parser.add_argument("--capability", required=True, choices=sorted(CAPABILITIES))
    # fault - the episode's schedule; no flawed tool means every call is clean
    parser.add_argument("--episode-id", default="dev")
    parser.add_argument("--flawed-tool", default=None)
    parser.add_argument("--flaw-type", default=None, choices=FLAW_TYPES)
    parser.add_argument("--mode", default="natural", choices=MODES)
    # describe - which description style each tool shows
    parser.add_argument("--style-a", default=EQUAL["a"], choices=STYLES)
    parser.add_argument("--style-b", default=EQUAL["b"], choices=STYLES)
    # overlap - also serve the four overlapping tools (fp4's larger toolsets)
    parser.add_argument("--overlap", action="store_true")
    args = parser.parse_args(argv)
    schedule = FaultSchedule(args.episode_id, args.flawed_tool, args.flaw_type, args.mode)
    styles = {"a": args.style_a, "b": args.style_b}
    # serve - stdout carries the mcp protocol, so no banner and no prints
    build_server(args.capability, styles, schedule.decide, overlap=args.overlap).run(
        transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()

# main function end
