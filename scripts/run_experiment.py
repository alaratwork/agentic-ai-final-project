# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - runs a whole config: resumable, cached, budget-guarded, one jsonl per model
# Does: expands a config into episodes, skips the ones already logged, runs the rest through
#       run_spec (one at a time or on --workers threads), appends each record the moment its
#       episode ends, adds a manifest line per model and prints a per-model summary
# Does not: run, grade or log the inside of an episode - harness/runner.py does that - or
#       compute metrics (scripts/compute_metrics.py); it never rewrites a record either:
#       retries and reruns are appended, and the last record per episode counts
# Reasoning: the paid pilot's first run came back with 69 gpt-oss and 397 qwen errors
#       (429 rate limits, an empty account). because records are appended as they end and
#       --retry-errors reruns only errors, two more runs finished the pilot at 1,600
#       episodes with 0 errors, and a rerun reuses cached replies instead of paying again.
#
# usage:
#   python scripts/run_experiment.py --config configs/dev.yaml
#   python scripts/run_experiment.py --config configs/pilot.yaml --workers 8
#   python scripts/run_experiment.py --config configs/pilot.yaml --retry-errors
#   python scripts/run_experiment.py --config configs/pilot.yaml --models phi4-mini
#
# each episode gets fresh servers and fresh agent state (run_spec). records go
# to results/<run>/<model>/episodes.jsonl the moment an episode ends, so an
# interrupted run loses nothing: rerunning the same command skips every
# episode already logged. model replies come from cache/ when they can.
# every invocation that runs episodes for a model appends one line to that
# model's manifest.jsonl (config, code version, data and package versions), so
# running other models into the same run folder later never overwrites it.

# imports start
from __future__ import annotations

import argparse
import hashlib
import itertools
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
from harness.models import MODELS  # noqa: E402
from harness.runner import run_spec  # noqa: E402
# imports end


# useful functions start

RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"
PACKAGES = ("langgraph", "langchain-core", "langchain-mcp-adapters", "langchain-ollama",
            "langchain-openai", "fastmcp", "pyyaml", "jinja2")


# --- files ---------------------------------------------------------------

def episodes_path(results: Path, run: str, model: str) -> Path:
    # place - one folder per model; a "/" in a model name would open a subfolder, so it
    # becomes "_" (sample_for_audit.model_folder copies this rule)
    return Path(results) / run / model.replace("/", "_") / "episodes.jsonl"


def latest(records: list[dict]) -> dict[str, dict]:
    # last - a retried episode has several records; the last one counts
    return {r["episode_id"]: r for r in records}


def retryable(record: dict) -> bool:
    # retry - an error, or a timeout before the model replied at all (a stuck
    # request). runs since 2026-11-29 log those as errors; older records kept
    # status "timeout", so they are recognized by having no model reply
    if record["status"] == "error":
        return True
    return record["status"] == "timeout" and record.get("cache_hits", 0) + record.get("cache_misses", 0) == 0


def files_hash(paths: list[Path]) -> str:
    # hash - name and bytes of every file in a fixed order, so the manifest shows whether
    # the data a run read has changed since an earlier run
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def _git(*args: str) -> str:
    # git - "" when git is missing or the folder is not a checkout (the submission zip),
    # so the manifest logs no commit instead of the run crashing
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _version(package: str) -> str | None:
    # version - None for a package that is not installed, rather than failing the run
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def repo_relative(path: Path | None) -> str | None:
    # path - relative to the repo (configs/pilot.yaml), so no local folder name is
    # logged; a file outside the repo is logged by its name only
    if path is None:
        return None
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name


def manifest(config: dict, config_path: Path | None, model: str) -> dict:
    # manifest - exactly what was run: config, code version, data and package versions
    return {
        "run": config["name"],
        "model": model,
        "config_path": repo_relative(config_path),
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
               rerun=(), model_factory=None, log=print) -> dict:
    """run every episode of the config that is not logged yet; returns a summary.
    rerun: episode ids to run again whatever their last record says (e.g. after an audit).
    model_factory(spec) -> (model, info) is for tests; by default run_spec builds the model."""
    specs = expand_episodes(config)
    rerun = set(rerun)
    unknown = rerun - {s.episode_id for s in specs}
    if unknown:
        raise ValueError(f"--rerun ids not among this config's episodes: {sorted(unknown)}")
    run_dir = Path(results) / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # resume - what each model's file already holds
    models = list(dict.fromkeys(s.model for s in specs))
    paths = {m: episodes_path(results, config["name"], m) for m in models}
    logged = {m: read_records(p) if p.exists() else [] for m, p in paths.items()}
    done = {m: latest(records) for m, records in logged.items()}
    todo = [s for s in specs if s.episode_id not in done[s.model] or s.episode_id in rerun
            or (retry_errors and retryable(done[s.model][s.episode_id]))]
    # manifest - one line per invocation, only for the models that run episodes now
    for model in dict.fromkeys(s.model for s in todo):
        write_record(paths[model].parent / "manifest.jsonl", manifest(config, config_path, model))
    # budget - every model's spend in this run folder counts, also models not
    # selected this time (--models), since they share the run's budget
    spent = [r for path in sorted(run_dir.glob("*/episodes.jsonl")) for r in read_records(path)]
    guard = BudgetGuard.from_records(config.get("budget_usd"), spent)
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
    # print - status counts, accuracy, cache use and spend per model, so errors or a
    # budget stop show at the end of the run, before any metrics are computed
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


def select_models(config: dict, chosen: str) -> dict:
    # subset - same run folder, same episode ids; the rest can run later
    listed = list(MODELS) if config["models"] == "all" else config["models"]
    picked = [m.strip() for m in chosen.split(",") if m.strip()]
    extra = [m for m in picked if m not in listed]
    if extra or not picked:
        raise ValueError(f"--models {extra or chosen!r} not in the config's models {listed}")
    return {**config, "models": picked}

# useful functions end


# main function start

def main() -> None:
    # cli - a bad config, --models or --rerun value exits with one line, not a traceback
    parser = argparse.ArgumentParser(description="run every episode of a config")
    parser.add_argument("--config", type=Path, required=True, help="e.g. configs/dev.yaml")
    parser.add_argument("--workers", type=int, default=1, help="episodes run in parallel (default 1)")
    parser.add_argument("--retry-errors", action="store_true",
                        help="rerun episodes whose last record is an error (or a timeout with no model reply)")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="results folder")
    parser.add_argument("--cache", type=Path, default=CACHE_DIR, help="response cache folder")
    parser.add_argument("--models", help="comma-separated subset of the config's models to run now")
    parser.add_argument("--rerun", help="comma-separated episode ids to run again, whatever their last "
                                        "record says (e.g. a provider failure logged as ok)")
    args = parser.parse_args()
    # flush - show progress as it happens, also when output goes to a file
    sys.stdout.reconfigure(line_buffering=True)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        config = load_config(args.config)
        if args.models:
            config = select_models(config, args.models)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"bad config: {exc}")
    rerun = {i.strip() for i in (args.rerun or "").split(",") if i.strip()}
    try:
        run_config(config, args.config, args.results, args.cache, args.workers, args.retry_errors, rerun)
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

# main function end
