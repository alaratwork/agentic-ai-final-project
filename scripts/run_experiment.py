# file:     scripts/run_experiment.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  run every episode of a config - resumable, cached, budget-guarded, one jsonl per model
# updated:  2026-11-29

# usage:
#   python scripts/run_experiment.py --config configs/dev.yaml
#   python scripts/run_experiment.py --config configs/pilot.yaml --workers 8
#   python scripts/run_experiment.py --config configs/pilot.yaml --retry-errors
#
# each episode gets fresh servers and fresh agent state (run_spec). records go
# to results/<run>/<model>/episodes.jsonl the moment an episode ends, so an
# interrupted run loses nothing: rerunning the same command skips every
# episode already logged. model replies come from cache/ when they can.

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# path - make `harness` importable when run as `python scripts/run_experiment.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from harness.budget import BudgetGuard  # noqa: E402
from harness.cache import CACHE_DIR, ResponseCache  # noqa: E402
from harness.episodes import CONDITIONS_PATH, TASKS_PATH, expand_episodes, load_config  # noqa: E402
from harness.logger import read_records, write_record  # noqa: E402
from harness.runner import run_spec  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"
PACKAGES = ("langgraph", "langchain-core", "langchain-mcp-adapters", "langchain-ollama",
            "langchain-openai", "fastmcp", "pyyaml", "jinja2")


# --- files ---------------------------------------------------------------

def episodes_path(results: Path, run: str, model: str) -> Path:
    return Path(results) / run / model.replace("/", "_") / "episodes.jsonl"


def latest(records: list[dict]) -> dict[str, dict]:
    # last - a retried episode has several records; the last one counts
    return {r["episode_id"]: r for r in records}


def files_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def manifest(config: dict, config_path: Path | None) -> dict:
    # manifest - exactly what was run: config, code version, data and package versions
    return {
        "run": config["name"],
        "config_path": str(config_path) if config_path else None,
        "config": config,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "hashes": {
            "conditions": files_hash([CONDITIONS_PATH]),
            "tasks": files_hash([TASKS_PATH]),
            "facts": files_hash(list((DATA_DIR / "facts").glob("*.yaml"))),
            "templates": files_hash(list((DATA_DIR / "templates").glob("*.j2"))),
            "world": files_hash(list((DATA_DIR / "world").glob("*.json"))),
        },
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES},
    }


# --- run -----------------------------------------------------------------

def run_config(config: dict, config_path: Path | None = None, results: Path = RESULTS_DIR,
               cache: Path = CACHE_DIR, workers: int = 1, retry_errors: bool = False,
               model_factory=None, log=print) -> dict:
    """run every episode of the config that is not logged yet; returns a summary.
    model_factory(spec) -> (model, info) is for tests; by default run_spec builds the model."""
    specs = expand_episodes(config)
    run_dir = Path(results) / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest(config, config_path), indent=2) + "\n")

    # resume - what each model's file already holds
    models = list(dict.fromkeys(s.model for s in specs))
    paths = {m: episodes_path(results, config["name"], m) for m in models}
    logged = {m: read_records(p) if p.exists() else [] for m, p in paths.items()}
    done = {m: latest(records) for m, records in logged.items()}
    todo = [s for s in specs if s.episode_id not in done[s.model]
            or (retry_errors and done[s.model][s.episode_id]["status"] == "error")]
    guard = BudgetGuard.from_records(config.get("budget_usd"),
                                     [r for records in logged.values() for r in records])
    store = ResponseCache(cache)
    locks = {m: threading.Lock() for m in models}
    counter = itertools.count(1)
    stopped: list[str] = []
    log(f"{config['name']}: {len(specs)} episodes · {len(specs) - len(todo)} already done · "
        f"{len(todo)} to run · workers {workers}")

    def one(spec):
        # budget - checked before every episode; once it says stop, the rest is skipped
        reason = guard.stop_reason()
        if reason:
            if not stopped:
                stopped.append(reason)
            return None
        model, info = model_factory(spec) if model_factory else (None, None)
        record = run_spec(spec, model=model, info=info, store=store) | {"run": config["name"]}
        with locks[spec.model]:
            write_record(paths[spec.model], record)
        guard.add(record)
        calls = record["cache_hits"] + record["cache_misses"]
        log(f"[{next(counter)}/{len(todo)}] {spec.model} {spec.task_id} {spec.cell} {spec.tool_order}"
            f" -> {record['status']}{' correct' if record['correct'] else ''}"
            f" ({record['wall_time']:.1f} s, {record['cache_hits']}/{calls} from cache)")
        return record

    ran = []
    interrupted = False
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if pool is None:
            for spec in todo:
                record = one(spec)
                if record is None:
                    break
                ran.append(record)
        else:
            futures = [pool.submit(one, spec) for spec in todo]
            ran = [r for r in (f.result() for f in futures) if r is not None]
    except KeyboardInterrupt:
        interrupted = True
        log("\ninterrupted - finished episodes are saved; rerun the same command to resume")
    finally:
        if pool is not None:
            pool.shutdown(wait=not interrupted, cancel_futures=True)

    summary = {"run": config["name"], "episodes": len(specs), "skipped": len(specs) - len(todo),
               "ran": len(ran), "stopped": stopped[0] if stopped else None,
               "interrupted": interrupted, "spend": guard.total(),
               "models": {m: summarize(paths[m]) for m in models if paths[m].exists()}}
    print_summary(summary, paths, log)
    return summary


# --- summary -------------------------------------------------------------

def summarize(path: Path) -> dict:
    # file - every episode of this model, its last record counting
    records = read_records(path)
    last = list(latest(records).values())
    n = len(last) or 1
    return {
        "episodes": len(last),
        "status": dict(Counter(r["status"] for r in last)),
        "correct": sum(r["correct"] for r in last),
        "wall_avg": sum(r["wall_time"] for r in last) / n,
        "tokens_in_avg": sum(r["tokens_in"] or 0 for r in last) / n,
        "tokens_out_avg": sum(r["tokens_out"] or 0 for r in last) / n,
        "model_calls": sum(r.get("cache_hits", 0) + r.get("cache_misses", 0) for r in last),
        "from_cache": sum(r.get("cache_hits", 0) for r in last),
        "spend": sum(r.get("cost_new") or 0.0 for r in records),
    }


def print_summary(summary: dict, paths: dict, log) -> None:
    log(f"\n{summary['run']}: ran {summary['ran']} now, {summary['skipped']} already done, "
        f"of {summary['episodes']} · new spend ${summary['spend']:.4f}")
    for model, s in summary["models"].items():
        n = s["episodes"]
        rel = paths[model].relative_to(REPO_ROOT) if paths[model].is_relative_to(REPO_ROOT) else paths[model]
        log(f"{model}  ({rel})")
        log("  status: " + " · ".join(f"{k} {v}" for k, v in sorted(s["status"].items())))
        log(f"  correct {s['correct']}/{n} ({100 * s['correct'] / max(n, 1):.1f}%) · wall {s['wall_avg']:.1f} s avg"
            f" · tokens {s['tokens_in_avg']:.0f} in / {s['tokens_out_avg']:.0f} out avg")
        log(f"  model calls {s['model_calls']}, {s['from_cache']} from cache · spend ${s['spend']:.4f}")
    if summary["stopped"]:
        log(f"STOPPED: {summary['stopped']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="run every episode of a config")
    parser.add_argument("--config", type=Path, required=True, help="e.g. configs/dev.yaml")
    parser.add_argument("--workers", type=int, default=1, help="episodes run in parallel (default 1)")
    parser.add_argument("--retry-errors", action="store_true",
                        help="rerun episodes whose last record has status error")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="results folder")
    parser.add_argument("--cache", type=Path, default=CACHE_DIR, help="response cache folder")
    args = parser.parse_args()
    # flush - show progress as it happens, also when output goes to a file
    sys.stdout.reconfigure(line_buffering=True)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        config = load_config(args.config)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"bad config: {exc}")
    run_config(config, args.config, args.results, args.cache, args.workers, args.retry_errors)


if __name__ == "__main__":
    main()
