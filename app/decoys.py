# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - one fastmcp server holding fp4's generic decoy tools, over stdio
# Does: loads app/data/decoys.yaml and serves each decoy with its own schema and a fixed
#       reply, and gives the stdio spec a client uses to start it as `python -m app.decoys`
# Does not: answer anything a task asks - a decoy's reply only says the request was taken
#       - or fail: faults stay on the task's two tools
# Reasoning: fp4's larger toolsets need tools from unrelated domains. one server for all
#       of them keeps an episode to a few processes; the agent binds only the decoys its
#       toolset lists (docs/fp4_design.md). it never prints, since stdout carries the
#       mcp protocol.

# imports start
from __future__ import annotations

import functools
import inspect
import sys
from pathlib import Path

import yaml
from fastmcp import FastMCP
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
DECOYS_PATH = REPO_ROOT / "app" / "data" / "decoys.yaml"
TYPES = {"string": str, "integer": int, "number": float}


@functools.lru_cache(maxsize=None)
def _read(path: str) -> tuple[dict, ...]:
    # read - once per process; every toolset an episode builds reads the same file
    decoys = yaml.safe_load(Path(path).read_text())["decoys"]
    return tuple(d | {"description": " ".join(d["description"].split())} for d in decoys)


def load_decoys(path: Path = DECOYS_PATH) -> list[dict]:
    # load - each decoy with a one-line description; copies, so a caller cannot change the cache
    return [dict(d) for d in _read(str(path))]


def decoy_names() -> list[str]:
    # names - in file order, which the toolset builder's draw starts from
    return [d["name"] for d in _read(str(DECOYS_PATH))]


def make_handler(decoy: dict):
    # handler - a function whose signature is the decoy's parameter list, so fastmcp
    # builds the schema from it, and whose reply is the decoy's fixed text
    params = [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=TYPES[kind])
              for name, kind in decoy["params"].items()]

    def handler(**kwargs) -> dict:
        return {"status": "ok", "result": decoy["reply"]}
    handler.__signature__ = inspect.Signature(params, return_annotation=dict)
    handler.__annotations__ = {p.name: p.annotation for p in params} | {"return": dict}
    handler.__name__ = decoy["name"]
    return handler


def build_decoy_server() -> FastMCP:
    # build - every decoy on one server; the agent binds only those its toolset lists
    mcp = FastMCP(name="decoy-server")
    for decoy in load_decoys():
        mcp.tool(name=decoy["name"], description=decoy["description"])(make_handler(decoy))
    return mcp


def decoy_connection() -> dict:
    # connect - how a client launches the decoy server as a subprocess, logs muted
    return {"transport": "stdio", "command": sys.executable, "args": ["-m", "app.decoys"],
            "cwd": str(REPO_ROOT), "env": {"FASTMCP_LOG_LEVEL": "CRITICAL"}}

# useful functions end


# main function start

def main() -> None:
    # serve - stdout carries the mcp protocol, so no banner and no prints
    build_decoy_server().run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()

# main function end
