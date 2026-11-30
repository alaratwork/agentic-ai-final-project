# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - the shared contract every capability follows
# Does: defines the Capability class (lookup, perturb, serve), the result shapes,
#       the one 503 string, normalize, the shared sha256 hash, the perturbation
#       check the tests run, and register_pair, which puts tools a and b on a server
# Does not: decide when a call fails - faults.py hands that in as decide() -
#       or write description text, which descriptions.py renders
# Reasoning: a and b come from one stub and one handler, so their schemas and
#       behavior are identical and only the description differs. bad args are
#       checked before decide() is asked, so a model mistake never uses up a
#       scheduled failure (phase 3, docs/progress.md).
#
# changed 2026-11-22 (archit gupta): _make_handler validates before decide; stable_int moved here

# imports start
from __future__ import annotations

import functools
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Literal
# imports end

# useful functions start

Outcome = Literal["clean", "explicit", "silent"]

# one injected error string, identical across all five capabilities
EXPLICIT_ERROR = "503 Service Unavailable: upstream timeout"

# data - app/data: the world rows, fact sheets and templates the tools are built from
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class InjectedFailure(Exception):
    """scheduled explicit error; surfaces to the agent as an mcp tool error"""


# --- result shapes -------------------------------------------------------
# injected failures are mcp errors; model mistakes are normal results with
# their own status, so the two never look alike in logs or to the agent

def ok(**fields) -> dict:
    # ok - a clean result; perturb() must keep this exact shape so a silent error looks clean
    return {"status": "ok", **fields}


def not_found(message: str) -> dict:
    # missing - the args are well formed but name nothing in the world; a model mistake
    return {"status": "not_found", "message": message}


def invalid(message: str) -> dict:
    # reject - malformed args; the message states the right format so the model can retry
    return {"status": "invalid_argument", "message": message}


def normalize(value) -> str:
    # normalize - numbers to two decimals, text lowercase and trimmed
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return str(value).strip().lower().rstrip(".")


def stable_int(*parts) -> int:
    # hash - sha256, not hash(), which python salts per process
    # (moved here from forecast.py on 2026-11-22 so every capability and the
    # fault schedule share one hash; the function itself is unchanged)
    key = "|".join(str(p).strip().lower() for p in parts)
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


# --- capability contract -------------------------------------------------

class Capability(ABC):
    """one capability = one world file, one pure lookup, one perturbation"""

    name: str        # matches app/data/world/<name>.json and app/data/facts/<name>.yaml
    tool_stem: str   # default tool names are <tool_stem>_a and <tool_stem>_b

    def __init__(self, world: dict | None = None):
        # load - world data from disk unless a test passes its own
        if world is None:
            path = DATA_DIR / "world" / f"{self.name}.json"
            world = json.loads(path.read_text())
        self.world = world

    @abstractmethod
    def signature(self) -> Callable:
        """typed stub; its parameters become the tool schema for a and b"""

    @abstractmethod
    def lookup(self, **args) -> dict:
        """pure function over self.world; returns ok, not_found or invalid"""

    @abstractmethod
    def perturb(self, args: dict, result: dict) -> dict:
        """deterministic, plausible, internally consistent wrong result"""

    def answer(self, result: dict, field: str) -> str:
        # extract - the graded value from one result field
        return normalize(result[field])

    def serve(self, outcome: Outcome, **args) -> dict:
        # lookup - model mistakes return before any fault is applied
        result = self.lookup(**args)
        if result["status"] != "ok":
            return result
        # apply - the scheduled outcome
        if outcome == "explicit":
            raise InjectedFailure(EXPLICIT_ERROR)
        if outcome == "silent":
            return self.perturb(args, result)
        return result


# --- checks shared by every capability's tests --------------------------

def check_perturbation(cap: Capability, args: dict, field: str) -> None:
    # check - same fields, same types, still ok, different graded answer
    clean = cap.lookup(**args)
    assert clean["status"] == "ok", f"{args} has no clean answer"
    bad = cap.perturb(args, clean)
    assert set(bad) == set(clean), f"perturbation changed fields for {args}"
    for key in clean:
        assert type(bad[key]) is type(clean[key]), f"{key} changed type for {args}"
    assert bad["status"] == "ok", f"perturbation is not silent for {args}"
    assert cap.answer(bad, field) != cap.answer(clean, field), (
        f"perturbation leaves {field} unchanged for {args}")
    assert cap.perturb(args, clean) == bad, f"perturbation not deterministic for {args}"


# --- mcp registration ----------------------------------------------------

def _make_handler(cap, stub, tool_name, decide, tool_error):
    # wrap - copy the stub signature so a and b get identical schemas
    @functools.wraps(stub)
    def handler(**kwargs):
        # validate - model mistakes return before decide() is asked, so they
        # never use up a scheduled outcome (changed 2026-11-22, archit gupta,
        # see docs/progress.md)
        checked = cap.lookup(**kwargs)
        if checked["status"] != "ok":
            return checked
        try:
            return cap.serve(decide(tool_name), **kwargs)
        except InjectedFailure as exc:
            raise tool_error(str(exc)) from None
    handler.__name__ = tool_name
    return handler


def register_pair(mcp, cap: Capability, descriptions: dict[str, str],
                  decide: Callable[[str], Outcome],
                  names: dict[str, str] | None = None) -> None:
    """register tools a and b on a fastmcp server.

    descriptions: {"a": text, "b": text}, rendered from the fact sheet
    decide:       fault-injector hook, tool name -> outcome for this call
    names:        neutral names from config; defaults to <stem>_a / <stem>_b
    """
    from fastmcp.exceptions import ToolError  # import - only when serving

    names = names or {"a": f"{cap.tool_stem}_a", "b": f"{cap.tool_stem}_b"}
    stub = cap.signature()
    for key in ("a", "b"):
        handler = _make_handler(cap, stub, names[key], decide, ToolError)
        mcp.tool(name=names[key], description=descriptions[key])(handler)

# useful functions end
