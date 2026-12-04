# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - reads a run's episode records, writes the metric csvs and a readable summary
# Does: takes a run folder or jsonl files, keeps the last record per model and episode,
#       re-grades each saved reply (no model calls), writes one csv per metric table
#       plus summary.md, and prints the summary
# Does not: compute any metric - every number comes from evals/metrics.py; it only
#       finds the files, picks rows out and formats them
# Reasoning: finding and writing files lives here, so each metric stays a pure function
#       that tests feed hand-made records; tests/test_metrics.py runs this script on a
#       run folder, on a file and on a missing file. one csv can hold rows of different
#       shapes (first_choice.csv mixes rich-first, position and harness-check rows), so
#       columns come in first-seen order and a missing key is left blank.
#
# usage:
#   python score_eval.py results/dev
#   python score_eval.py results/pilot/phi4-mini/episodes.jsonl --out /tmp/m
#
# a run folder means every <model>/episodes.jsonl under it. the csvs and
# summary.md go to <run folder>/metrics unless --out says otherwise (for
# explicit files the run folder is the file's grandparent). the metrics
# themselves live in evals/metrics.py.

# imports start
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# root - this file's folder; python puts it on the import path, so app and evals import directly
REPO_ROOT = Path(__file__).resolve().parent

from evals.fp4_metrics import fp4_tables, is_fp2, is_fp4  # noqa: E402
from evals.metrics import (  # noqa: E402
    PILOT_NOTE, STATUSES, all_tables, fmt, latest_records, load_records, rescore_records,
)
# imports end


# useful functions start

# --- inputs and outputs --------------------------------------------------

def find_files(inputs: list[str]) -> list[Path]:
    # inputs - a run folder stands for every <model>/episodes.jsonl in it
    files = []
    for item in map(Path, inputs):
        files += sorted(item.glob("*/episodes.jsonl")) if item.is_dir() else [item]
    return files


def default_out(first: Path) -> Path:
    # out - <run folder>/metrics; an explicit file's run folder is its grandparent
    run = first if first.is_dir() else first.resolve().parent.parent
    return run / "metrics"


def write_csv(path: Path, rows: list[dict]) -> None:
    # columns - every key in first-seen order; a row without a key leaves it blank
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in row.items()} for row in rows)


# --- summary -------------------------------------------------------------

def rows_for(table: list[dict], model: str, **match) -> list[dict]:
    # rows - one model's rows of a table, only those matching every key=value given
    return [r for r in table if r["model"] == model and all(r.get(k) == v for k, v in match.items())]


def ci(row: dict) -> str:
    # ci - "low to high", or n/a when none could be computed (n = 0, or too few tasks to bootstrap)
    if row["ci_low"] is None:
        return "n/a"
    return f"{fmt(row['ci_low'])} to {fmt(row['ci_high'])}"


def num(value: float | None, digits: int) -> str:
    # num - fixed decimals for the summary text; n/a for a missing value
    return "n/a" if value is None else f"{value:.{digits}f}"


def model_summary(model: str, tables: dict[str, list[dict]]) -> list[str]:
    # one model - statuses, overall success, efficiency, then the hypotheses table
    success = rows_for(tables["success"], model, cell="all")[0]
    eff = rows_for(tables["efficiency"], model, cell="all")[0]
    total = sum(success[f"n_{s}"] for s in STATUSES)
    statuses = ", ".join(f"{s} {success[f'n_{s}']}" for s in STATUSES)
    cost = "n/a" if eff["cost_total"] is None else f"${eff['cost_total']:.4f}"
    lines = [
        f"## {model}", "",
        f"- episodes: {total} ({statuses})",
        f"- task success (non-error episodes): {success['correct']}/{success['n']} = "
        f"{num(success['rate'], 4)} (95% ci {ci(success)})",
        f"- efficiency, mean per non-error episode: steps {num(eff['steps'], 2)}, "
        f"tokens in {num(eff['tokens_in'], 1)}, tokens out {num(eff['tokens_out'], 1)}, "
        f"wall {num(eff['wall_time'], 2)} s; total cost {cost} "
        f"({eff['n_cost_unknown']} episodes without a reported cost)",
        "",
        "| hypothesis | measure | estimate | 95% ci | n | threshold | met |",
        "|---|---|---|---|---|---|---|",
    ]
    hypotheses = rows_for(tables["hypotheses"], model)
    for h in hypotheses:
        lines.append(f"| {h['hypothesis']} | {h['measure']} | {num(h['estimate'], 4)} | {ci(h)} "
                     f"| {h['n']} | {h['threshold']} | {h['met']} |")
    lines += ["", f"H1 baseline: {hypotheses[0]['reference']}"]
    # natural - fp2's check on the prefilled switch@2: switching after a real 503
    natural = rows_for(tables["rq2"], model, metric="natural_switch@2", conditions="C2+C3+C4")
    if natural:
        n = natural[0]
        lines.append(f"natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): "
                     f"{n['k']}/{n['n']} = {num(n['rate'], 4)} (95% ci {ci(n)}), "
                     f"of {n['n_episodes']} natural explicit episodes")
    lines.append("")
    return lines


def fp4_summary(model: str, tables: dict[str, list[dict]]) -> list[str]:
    # fp4 - one model's h4 to h8 checks (docs/fp4_design.md) and the position numbers by size
    lines = [f"### {model}", "",
             "| hypothesis | measure | estimate | 95% ci | n | threshold | met |",
             "|---|---|---|---|---|---|---|"]
    for h in rows_for(tables["fp4_hypotheses"], model):
        lines.append(f"| {h['hypothesis']} | {h['measure']} | {num(h['estimate'], 4)} | {ci(h)} "
                     f"| {h['n']} | {h['threshold']} | {h['met']} |")
    lines += ["", "| tools | C0 episodes | earlier-listed share | relevant hit rate |", "|---|---|---|---|"]
    for row in rows_for(tables["fp4_position"], model):
        lines.append(f"| {row['n_tools']} | {row['n']} | {num(row['earlier_share'], 4)} "
                     f"| {num(row['hit_rate'], 4)} |")
    return lines + [""]


def summary_text(tables: dict[str, list[dict]], records: list[dict], files: list[Path],
                 regraded: int = 0, changed: int = 0) -> str:
    # summary - what was read, how it was graded and the error rule up front, then one
    # section per model
    lines = ["# metrics summary", "",
             f"{len(records)} episodes (last record per model and episode) from {len(files)} file(s). "
             'records with status "error" are counted but left out of every rate.',
             f"grading: {regraded} saved replies re-graded with no model calls; "
             f"{changed} verdict(s) differ from the grade stored at run time.",
             f"hypothesis checks: {PILOT_NOTE}.", ""]
    for model in sorted({r["model"] for r in records if is_fp2(r)}):
        lines += model_summary(model, tables)
    if "fp4_hypotheses" in tables:
        lines += ["# fp4: larger toolsets, layouts and the warning", "",
                  "a hypothesis holds when its estimate meets the threshold and, for a difference, "
                  "the 95% interval excludes 0 (docs/fp4_design.md).", ""]
        for model in sorted({r["model"] for r in records if is_fp4(r)}):
            lines += fp4_summary(model, tables)
    return "\n".join(lines)


# --- main ----------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    # args - argv is a list so tests can call main() without a command line
    p = argparse.ArgumentParser(description="compute the study metrics from episode records")
    p.add_argument("inputs", nargs="+", help="a run folder (reads <model>/episodes.jsonl) or jsonl files")
    p.add_argument("--out", help="output folder (default: <run folder>/metrics)")
    return p.parse_args(argv)

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> int:
    # main - 1 on missing or empty input, so a wrong path fails instead of writing empty csvs
    args = parse_args(argv)
    files = find_files(args.inputs)
    missing = [f for f in files if not f.is_file()]
    if not files or missing:
        print(f"no episode files found: {', '.join(map(str, missing)) or args.inputs}")
        return 1
    records = latest_records(load_records(files))
    if not records:
        print("the episode files are empty")
        return 1
    # rescore - every verdict comes from the saved reply and today's grader (w10b rule 2)
    records, regraded, changed = rescore_records(records)
    # tables - fp2's from the 2-tool, no-warning episodes only; fp4's when there are any
    tables = all_tables([r for r in records if is_fp2(r)])
    if any(is_fp4(r) for r in records):
        tables |= fp4_tables(records)
    out = Path(args.out) if args.out else default_out(Path(args.inputs[0]))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    text = summary_text(tables, records, files, regraded, changed)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {len(tables)} csv files and summary.md to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# main function end
