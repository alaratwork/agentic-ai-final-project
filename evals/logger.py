# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# MEASUREMENT layer - one jsonl record per episode, failures included
# Does: builds an episode's record (spec, model and settings, every tool call, grade,
#       tokens, cost, status, error), hashes a spec into an episode id, and appends
#       records to a jsonl file or reads them back
# Does not: run or grade episodes - runner.py and grader.py do, and it copies their
#       results - and never rewrites a line already written
# Reasoning: append-only keeps every attempt, and a crashed episode still gets a record
#       with status "error", so failures are counted, never dropped. the pilot's qwen
#       file holds 850 records for 400 episodes; readers take each episode's last one.

# imports start
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.budget import FREE_PROVIDERS
# imports end


# useful functions start

# required - the fields every record must carry, in this order
REQUIRED = (
    "episode_id", "task_id", "condition", "episode_type", "tool_order", "rep", "seed",
    "model", "provider", "returned_model_id", "settings", "tool_calls", "first_tool",
    "final_answer", "correct", "matches_perturbed", "steps", "tokens_in", "tokens_out",
    "cost", "wall_time", "status",
)


def make_episode_id(spec: dict) -> str:
    # id - a stable hash of everything that defines the episode
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def returned_model_id(messages: list) -> str | None:
    # model - the id the provider says it served; more than one means it changed mid-episode
    ids = {(getattr(m, "response_metadata", None) or {}).get("model_name") for m in messages}
    return ", ".join(sorted(i for i in ids if i)) or None


def returned_provider(messages: list) -> str | None:
    # provider - the upstream openrouter says served each reply (none for local models)
    names = {(getattr(m, "response_metadata", None) or {}).get("provider") for m in messages}
    return ", ".join(sorted(n for n in names if n)) or None


def build_record(spec: dict, info: dict, result: dict | None, grade: dict | None,
                 wall_time: float, error: str | None = None, mismatches: int = 0) -> dict:
    """assemble one episode record. result and grade are None when the episode crashed."""
    tool_log = result["tool_log"] if result else []
    grade = grade or {}
    return {
        # id - generated specs carry their own (phase 7); hand-built ones are hashed
        "episode_id": spec.get("episode_id") or make_episode_id(spec),
        "task_id": spec["task_id"],
        "condition": spec["condition"],
        "cell": spec.get("cell"),
        "study": spec.get("study"),
        "episode_type": spec["episode_type"],
        "tool_order": spec["tool_order"],
        "rep": spec["rep"],
        "seed": spec["seed"],
        "model": info["model"],
        "provider": info["provider"],
        "returned_model_id": returned_model_id(result["messages"]) if result else None,
        "returned_provider": returned_provider(result["messages"]) if result else None,
        "settings": info["settings"],
        # styles - which tool showed the rich or poor description (the manipulated variable)
        "styles": spec.get("styles"),
        # toolset - fp4: how many tools, where the relevant two sat, the warning, and every
        # tool the agent was shown in order (fp2 episodes: 2, no layout, no warning, a then b)
        "tool_exposure": spec.get("tool_exposure"),
        "n_tools": spec.get("n_tools", 2),
        "layout": spec.get("layout"),
        "prompt_variant": spec.get("prompt_variant", "none"),
        "tool_list": spec.get("tool_list"),
        "fault": spec["fault"],
        # prompt - the system prompt as sent, so the study b note is auditable
        "note": spec.get("note"),
        "system_prompt": spec.get("system_prompt"),
        # prefill - the harness-made first call of a prefilled episode (not an agent action)
        "prefill": result.get("prefill") if result else None,
        "tool_calls": tool_log,
        "first_tool": tool_log[0]["tool"] if tool_log else None,
        "final_text": result["final_text"] if result else "",
        "final_answer": grade.get("final_answer"),
        "expected": grade.get("expected"),
        "perturbed_answer": grade.get("perturbed"),
        "correct": bool(grade.get("correct")),
        "matches_perturbed": bool(grade.get("matches_perturbed")),
        "grade_status": grade.get("grade_status"),
        "named_tool": result["named_tool"] if result else False,
        "steps": result["steps"] if result else 0,
        # ended - why each model reply stopped (stop, tool_calls, length, error)
        "finish_reasons": result.get("finish_reasons") if result else None,
        "tokens_in": result["tokens_in"] if result else 0,
        "tokens_out": result["tokens_out"] if result else 0,
        # cost - provider-reported cost of every reply (runner); our own servers are free
        "cost": (result or {}).get("cost", 0.0 if info["provider"] in FREE_PROVIDERS else None),
        "wall_time": round(wall_time, 3),
        "status": result["status"] if result and not error else "error",
        "error": error,
        "schedule_mismatches": mismatches,
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }


def write_record(path: Path, record: dict) -> None:
    # append - one line per episode; the file is never rewritten
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_records(path: Path) -> list[dict]:
    # read - every line in file order; run_eval and metrics keep each episode's last one
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

# useful functions end
