# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONDITION layer - expands the conditions and a run config into the full list of episode specs
# Does: checks conditions.yaml and a run config, turns the conditions into the 20 cells,
#       and crosses models x reps x tasks x cells x tool orders into frozen EpisodeSpecs
#       with their ids and seeds; python -m evals.episodes previews the list
# Does not: run anything or touch the servers, prompts or model - runner.py, prompts.py,
#       prefill.py and servers.py read the specs it makes
# Reasoning: every check is strict, because a typo in either file would otherwise drop or
#       change episodes without an error. tests/test_episodes.py (29 tests) pins the 20
#       cells, 1,600 specs for 40 tasks and the 80-episode dev config.
#
# conditions.yaml says what each condition is; a run config (configs/dev.yaml,
# later pilot.yaml) picks models, tasks, cells, tool orders and reps.
# expand_episodes() crosses them into one EpisodeSpec per episode (fp2 4.3:
# "a generator expands it into the full episode list").
#
# ids and seeds
#   episode_id = hash of everything that defines the episode except the model,
#   so the same episode gets the same id, seed and failure schedule on every
#   model (paired comparisons). a record is identified by (model, episode_id).
#   seed = derived from episode_id; a new rep gives a new id, so a new seed.

# imports start
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from app.capabilities import CAPABILITIES
from app.capabilities.base import stable_int
from app.descriptions import STYLES
from app.faults import FLAW_TYPES
from app.models import MODELS
from evals.logger import make_episode_id
# imports end


# useful functions start

# data - evals/data: the condition definitions and the task set
DATA_DIR = Path(__file__).resolve().parent / "data"
CONDITIONS_PATH = DATA_DIR / "conditions.yaml"
TASKS_PATH = DATA_DIR / "tasks.yaml"

STUDIES = ("A", "B")
TOOL_ORDERS = ("ab", "ba")
EXPOSURES = ("task_pairs", "all")
CONDITION_KEYS = {"study", "styles", "flawed", "note", "prefilled"}
CONFIG_KEYS = {"name", "models", "tasks", "cells", "tool_orders", "reps", "tool_exposure", "budget_usd"}
OPTIONAL_KEYS = {"tool_exposure", "budget_usd"}
SEED_RANGE = 2**31  # ollama and openrouter take a 32-bit seed


@dataclass(frozen=True)
class Cell:
    """one condition x flaw type x episode type, written for tool order "ab"."""
    name: str               # e.g. "C0", "C3-silent", "C4-explicit-prefilled"
    condition: str          # e.g. "C4"
    study: str              # "A" or "B"
    episode_type: str       # "natural" or "prefilled"
    flaw_type: str | None   # "explicit", "silent", or None when no tool fails
    style_a: str
    style_b: str
    flawed: str | None      # "a", "b", or None
    note: bool              # study b reliability note


@dataclass(frozen=True)
class EpisodeSpec:
    """everything that defines one episode; the runner needs nothing else."""
    episode_id: str
    task_id: str
    capability: str
    cell: str
    condition: str
    study: str
    episode_type: str
    flaw_type: str | None
    tool_order: str
    style_a: str            # after applying the tool order
    style_b: str
    flawed_tool: str | None  # full tool name, e.g. "forecast_lookup_a"
    note: bool
    rep: int
    seed: int
    model: str
    tool_exposure: str

    @property
    def styles(self) -> dict[str, str]:
        # shape - what describe_pair and stdio_connection take
        return {"a": self.style_a, "b": self.style_b}

    def schedule_params(self) -> dict:
        # fault - keyword arguments for FaultSchedule(**params)
        return {"episode_id": self.episode_id, "flawed_tool": self.flawed_tool,
                "flaw_type": self.flaw_type, "mode": self.episode_type}

    def to_dict(self) -> dict:
        # dict - the plain fields; runner.record_spec adds styles, fault and prompt for the log
        return asdict(self)


# --- conditions -> cells -------------------------------------------------

def load_conditions(path: Path = CONDITIONS_PATH) -> dict:
    # load - checked as it is read, so no caller can use an unchecked conditions file
    doc = yaml.safe_load(Path(path).read_text())
    validate_conditions(doc)
    return doc


def validate_conditions(doc: dict) -> None:
    # check - a typo in conditions.yaml must stop the run, not change the study
    flaw_types = doc.get("flaw_types")
    if not flaw_types or not set(flaw_types) <= set(FLAW_TYPES):
        raise ValueError(f"flaw_types must be a non-empty subset of {FLAW_TYPES}")
    for name, cond in doc["conditions"].items():
        where = f"condition {name}"
        if set(cond) != CONDITION_KEYS:
            raise ValueError(f"{where}: keys must be {sorted(CONDITION_KEYS)}, got {sorted(cond)}")
        if cond["study"] not in STUDIES:
            raise ValueError(f"{where}: study must be one of {STUDIES}")
        if set(cond["styles"]) != {"a", "b"} or not set(cond["styles"].values()) <= set(STYLES):
            raise ValueError(f"{where}: styles must give a and b one of {STYLES}")
        if cond["flawed"] not in ("a", "b", None):
            raise ValueError(f"{where}: flawed must be a, b or null")
        if not isinstance(cond["note"], bool) or not isinstance(cond["prefilled"], bool):
            raise ValueError(f"{where}: note and prefilled must be true or false")
        if cond["prefilled"] and cond["flawed"] is None:
            raise ValueError(f"{where}: a prefilled cell needs a flawed tool")


def expand_cells(doc: dict) -> list[Cell]:
    # expand - a reliable condition is one cell; a flawed one is one cell per
    # flaw type, plus one prefilled cell per flaw type when prefilled is true
    cells = []
    for name, cond in doc["conditions"].items():
        common = {"condition": name, "study": cond["study"], "style_a": cond["styles"]["a"],
                  "style_b": cond["styles"]["b"], "flawed": cond["flawed"], "note": cond["note"]}
        if cond["flawed"] is None:
            cells.append(Cell(name=name, episode_type="natural", flaw_type=None, **common))
            continue
        types = ["natural", "prefilled"] if cond["prefilled"] else ["natural"]
        for episode_type in types:
            for flaw in doc["flaw_types"]:
                suffix = "-prefilled" if episode_type == "prefilled" else ""
                cells.append(Cell(name=f"{name}-{flaw}{suffix}", episode_type=episode_type,
                                  flaw_type=flaw, **common))
    return cells


def apply_order(cell: Cell, order: str) -> tuple[dict[str, str], str | None]:
    # swap - order "ba" gives tool b everything tool a had (style and flaw), and
    # the reverse; tools are still listed a then b
    styles = {"a": cell.style_a, "b": cell.style_b}
    if order == "ab":
        return styles, cell.flawed
    flawed = {"a": "b", "b": "a"}[cell.flawed] if cell.flawed else None
    return {"a": styles["b"], "b": styles["a"]}, flawed


# --- run config -> episode specs -----------------------------------------

def load_tasks(path: Path = TASKS_PATH) -> dict[str, dict]:
    # tasks - by id; the file stores no answers, grader.grade computes them each time
    return {t["id"]: t for t in yaml.safe_load(Path(path).read_text())["tasks"]}


def load_config(path: Path) -> dict:
    # load - validated on read, so a bad config stops before any episode runs
    config = yaml.safe_load(Path(path).read_text())
    validate_config(config)
    return config


def _pick(value, known, what: str) -> list:
    # pick - "all" or a non-empty list of known names, no repeats, in given order
    if value == "all":
        return list(known)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{what} must be 'all' or a non-empty list")
    if len(set(value)) != len(value):
        raise ValueError(f"{what} lists a name twice: {value}")
    unknown = [v for v in value if v not in known]
    if unknown:
        raise ValueError(f"unknown {what} {unknown}; known: {sorted(known)}")
    return list(value)


def validate_config(config: dict, cells: list[Cell] | None = None,
                    tasks: dict | None = None, require_budget: bool = True) -> None:
    # check - unknown keys and names are errors, so a typo cannot drop episodes
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown config key(s) {sorted(unknown)}; allowed: {sorted(CONFIG_KEYS)}")
    missing = CONFIG_KEYS - OPTIONAL_KEYS - set(config)
    if missing:
        raise ValueError(f"config is missing {sorted(missing)}")
    if not isinstance(config["name"], str) or not config["name"]:
        raise ValueError("name must be a non-empty string")
    cells = cells if cells is not None else expand_cells(load_conditions())
    tasks = tasks if tasks is not None else load_tasks()
    _pick(config["models"], MODELS, "models")
    _pick(config["tasks"], tasks, "tasks")
    _pick(config["cells"], [c.name for c in cells], "cells")
    _pick(config["tool_orders"], TOOL_ORDERS, "tool_orders")
    reps = config["reps"]
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError("reps must be a whole number of at least 1")
    if config.get("tool_exposure", "task_pairs") not in EXPOSURES:
        raise ValueError(f"tool_exposure must be one of {EXPOSURES}")
    # budget - total usd limit for the run; required as soon as a model costs money
    budget = config.get("budget_usd")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float))
                               or budget < 0):
        raise ValueError("budget_usd must be a number of at least 0")
    paid = [m for m in _pick(config["models"], MODELS, "models") if MODELS[m]["backend"] != "ollama"]
    if paid and budget is None and require_budget:
        raise ValueError(f"budget_usd is required when the config has paid models {paid}")


def expand_episodes(config: dict, conditions: dict | None = None,
                    tasks: dict | None = None, require_budget: bool = True) -> list[EpisodeSpec]:
    """cross models x reps x tasks x cells x tool orders into episode specs.
    require_budget=False is for building single specs that are not a paid run."""
    cells = expand_cells(conditions or load_conditions())
    tasks = tasks or load_tasks()
    validate_config(config, cells, tasks, require_budget)
    by_name = {c.name: c for c in cells}
    exposure = config.get("tool_exposure", "task_pairs")
    specs = []
    for model in _pick(config["models"], MODELS, "models"):
        for rep in range(config["reps"]):
            for task_id in _pick(config["tasks"], tasks, "tasks"):
                capability = tasks[task_id]["capability"]
                if capability not in CAPABILITIES:
                    raise ValueError(f"task {task_id}: capability '{capability}' is not built")
                stem = CAPABILITIES[capability].tool_stem
                for cell_name in _pick(config["cells"], by_name, "cells"):
                    cell = by_name[cell_name]
                    for order in _pick(config["tool_orders"], TOOL_ORDERS, "tool_orders"):
                        specs.append(_make_spec(cell, order, task_id, capability, stem,
                                                rep, model, exposure))
    # check - two specs with the same id would overwrite each other in the log
    keys = Counter((s.model, s.episode_id) for s in specs)
    dupes = [k for k, n in keys.items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate episodes: {dupes[:3]}")
    return specs


def spec_for(task_id: str, cell: str, order: str = "ab", rep: int = 0, model: str = "phi4-mini",
             tool_exposure: str = "task_pairs") -> EpisodeSpec:
    # one - the spec a full run would give this episode (same id, same seed)
    config = {"name": "one", "models": [model], "tasks": [task_id], "cells": [cell],
              "tool_orders": [order], "reps": rep + 1, "tool_exposure": tool_exposure}
    return next(s for s in expand_episodes(config, require_budget=False) if s.rep == rep)


def _make_spec(cell: Cell, order: str, task_id: str, capability: str, stem: str,
               rep: int, model: str, exposure: str) -> EpisodeSpec:
    # build - styles and flaw are stored with the tool order already applied, so the
    # runner never has to swap them itself
    styles, flawed = apply_order(cell, order)
    # id - every field that defines the episode except model and seed
    trial = {"task_id": task_id, "capability": capability, "cell": cell.name,
             "condition": cell.condition, "study": cell.study,
             "episode_type": cell.episode_type, "flaw_type": cell.flaw_type,
             "tool_order": order, "style_a": styles["a"], "style_b": styles["b"],
             "flawed_tool": f"{stem}_{flawed}" if flawed else None, "note": cell.note,
             "rep": rep, "tool_exposure": exposure}
    episode_id = make_episode_id(trial)
    seed = stable_int("seed", episode_id) % SEED_RANGE
    return EpisodeSpec(episode_id=episode_id, seed=seed, model=model, **trial)


# --- command line --------------------------------------------------------

def _line(s: EpisodeSpec) -> str:
    # line - fixed-width columns, so a long --list stays readable
    return (f"{s.episode_id}  {s.model:<10} {s.task_id:<6} {s.cell:<24} {s.tool_order}  "
            f"a={s.style_a:<4} b={s.style_b:<4} flawed={s.flawed_tool or '-':<19} "
            f"note={'yes' if s.note else 'no ':<3} seed={s.seed}")

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> None:
    # preview - what a config will run and how the total splits, before any model is called
    parser = argparse.ArgumentParser(description="expand a run config into episode specs")
    parser.add_argument("config", type=Path, help="run config, e.g. configs/dev.yaml")
    parser.add_argument("--list", action="store_true", help="print every spec, not the first 4")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    specs = expand_episodes(config)
    sizes = {k: len(_pick(config[k], known, k)) for k, known in
             [("models", MODELS), ("tasks", load_tasks()),
              ("cells", [c.name for c in expand_cells(load_conditions())]),
              ("tool_orders", TOOL_ORDERS)]}
    # show - the total and how it splits, then the specs themselves
    print(f"{args.config}: {len(specs)} episodes = {sizes['models']} model(s) x {config['reps']} rep(s)"
          f" x {sizes['tasks']} task(s) x {sizes['cells']} cell(s) x {sizes['tool_orders']} order(s)")
    for field in ("episode_type", "study", "condition", "tool_order"):
        counts = Counter(getattr(s, field) for s in specs)
        print(f"  by {field}: " + " · ".join(f"{k} {n}" for k, n in counts.items()))
    print()
    for s in specs if args.list else specs[:4]:
        print(_line(s))
    if not args.list and len(specs) > 4:
        print(f"... {len(specs) - 4} more (use --list)")


if __name__ == "__main__":
    main()

# main function end
