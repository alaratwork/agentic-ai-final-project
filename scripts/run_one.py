# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - runs one episode on one model and shows it call by call (debug tool)
# Does: builds one episode (task x cell x tool order x rep) with spec_for, runs it, appends
#       its record to results/dev/episodes.jsonl (or --out), and prints the prompt, the
#       prefilled call, every tool call with its injected outcome, the reply and the grade
# Does not: use the response cache or the budget guard, or skip an episode already
#       logged - every run asks the model again; batches are scripts/run_experiment.py
# Reasoning: a cell names the whole condition, so the old per-variable flags were dropped
#       (phase 8) and a debug run cannot drift from the real episode. it says why no tool
#       ran, because phi-4-mini sometimes writes its call as text (st-01 in phase 6), and
#       warns when a call disagrees with the fault schedule, which means a harness bug.
#
# the episode is built by harness.episodes, so it has the same id, seed,
# descriptions, fault schedule, prompt and prefill it gets in a full run.
# examples:
#   python scripts/run_one.py --task fc-01                       (C0, order ab)
#   python scripts/run_one.py --task fc-01 --cell C1 --order ba  (rich description on b)
#   python scripts/run_one.py --task fc-01 --cell C4-explicit-prefilled

# imports start
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# path - make `harness` importable when run as `python scripts/run_one.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from harness.episodes import EXPOSURES, TOOL_ORDERS, spec_for  # noqa: E402
from harness.logger import write_record  # noqa: E402
from harness.runner import run_spec  # noqa: E402
# imports end


# useful functions start

DEFAULT_OUT = REPO_ROOT / "results" / "dev" / "episodes.jsonl"


def parse_args() -> argparse.Namespace:
    # args - task, cell, order, rep and exposure fix the episode's id and seed; model does not
    parser = argparse.ArgumentParser(description="run one episode end to end and log the record")
    parser.add_argument("--task", required=True, help="task id, e.g. fc-01")
    parser.add_argument("--cell", default="C0", help="e.g. C0, C1, C3-silent, C4-explicit-prefilled")
    parser.add_argument("--order", choices=TOOL_ORDERS, default="ab",
                        help="ab: the condition as written; ba: tools a and b swap roles")
    parser.add_argument("--rep", type=int, default=0, help="repetition; each rep has its own seed")
    parser.add_argument("--model", default="phi4-mini")
    parser.add_argument("--exposure", choices=EXPOSURES, default="task_pairs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def show_call(label: str, call: dict) -> None:
    # call - one tool call with its step, latency and injected outcome, then its result
    print(f"{label} (step {call['step']}) {call['tool']}({json.dumps(call['args'])})"
          f"  [{call['latency_ms']} ms] injected={call.get('injected')}")
    print(f"  -> {'ERROR ' if call['is_error'] else ''}{call['result']}\n")

# useful functions end


# main function start

def main() -> None:
    # main - an unknown task, cell or model exits with the known names, not a traceback
    args = parse_args()
    try:
        spec = spec_for(args.task, args.cell, args.order, args.rep, args.model, args.exposure)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"episode {spec.episode_id} · task {spec.task_id} · cell {spec.cell} · order {spec.tool_order}"
          f" · rep {spec.rep} · seed {spec.seed} · model {spec.model}")
    print(f"descriptions: a={spec.style_a} b={spec.style_b} · "
          f"fault: {spec.flawed_tool or 'none'} {spec.flaw_type or ''} ({spec.episode_type})\n")

    record = run_spec(spec)
    write_record(args.out, record)

    # show - the prompt, the prefilled call, then what the agent did, call by call
    print(f"SYSTEM\n{record['system_prompt']}\n")
    if record["prefill"]:
        show_call("PREFILLED CALL", record["prefill"])
    for i, call in enumerate(record["tool_calls"], 1):
        show_call(f"TOOL CALL {i}", call)
    if not record["tool_calls"]:
        print("(no agent tool calls)\n")
    print(f"FINAL REPLY\n{record['final_text'] or '(none)'}\n")
    if record["error"]:
        print(f"ERROR {record['error']}")
    if record["status"] == "no_tool_call":
        print("note: no tool ran;", "the reply names a tool (call written as text)"
              if record["named_tool"] else "the model answered without trying a tool")
    if record["schedule_mismatches"]:
        print(f"WARNING {record['schedule_mismatches']} tool call(s) disagree with the fault schedule (harness bug)")
    print(f"status {record['status']} · steps {record['steps']} · "
          f"tokens {record['tokens_in']} in / {record['tokens_out']} out · {record['wall_time']:.1f} s")
    print(f"answer {record['final_answer']!r} · expected {record['expected']!r} · "
          f"perturbed {record['perturbed_answer']!r} · grade {record['grade_status']}"
          f" · matches_perturbed {record['matches_perturbed']}")
    print(f"record -> {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out}")
    print("CORRECT" if record["correct"] else "WRONG")


if __name__ == "__main__":
    main()

# main function end
