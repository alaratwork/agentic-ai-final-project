# file:     scripts/compute_metrics.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  read a run's episode records and write the metric csvs plus a readable summary
# updated:  2026-11-29

# usage:
#   python scripts/compute_metrics.py results/dev
#   python scripts/compute_metrics.py results/pilot/phi4-mini/episodes.jsonl --out /tmp/m
#
# a run folder means every <model>/episodes.jsonl under it. the csvs and
# summary.md go to <run folder>/metrics unless --out says otherwise (for
# explicit files the run folder is the file's grandparent). the metrics
# themselves live in harness/metrics.py.

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# path - make `harness` importable when run as `python scripts/compute_metrics.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from harness.metrics import (  # noqa: E402
    PILOT_NOTE, STATUSES, all_tables, fmt, latest_records, load_records,
)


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
    return [r for r in table if r["model"] == model and all(r.get(k) == v for k, v in match.items())]


def ci(row: dict) -> str:
    if row["ci_low"] is None:
        return "n/a"
    return f"{fmt(row['ci_low'])} to {fmt(row['ci_high'])}"


def num(value: float | None, digits: int) -> str:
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


def summary_text(tables: dict[str, list[dict]], records: list[dict], files: list[Path]) -> str:
    lines = ["# metrics summary", "",
             f"{len(records)} episodes (last record per model and episode) from {len(files)} file(s). "
             'records with status "error" are counted but left out of every rate.',
             f"hypothesis checks: {PILOT_NOTE}.", ""]
    for model in sorted({r["model"] for r in records}):
        lines += model_summary(model, tables)
    return "\n".join(lines)


# --- main ----------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="compute the study metrics from episode records")
    p.add_argument("inputs", nargs="+", help="a run folder (reads <model>/episodes.jsonl) or jsonl files")
    p.add_argument("--out", help="output folder (default: <run folder>/metrics)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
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
    tables = all_tables(records)
    out = Path(args.out) if args.out else default_out(Path(args.inputs[0]))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    text = summary_text(tables, records, files)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {len(tables)} csv files and summary.md to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
