# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - samples graded episodes for a blind human audit of the grader, then scores it
# Does: draws a fixed-seed sample of logged episodes (crashes left out), split evenly across
#       models and between graded correct and wrong, writes a blind labeling sheet with trace
#       pages and a separate grader key, and after labeling reports agreement and kappa
# Does not: grade anything - the verdicts come from the logged records - or draw the trace
#       pages itself (view_trace.render_trace does, with blind=True); it never overwrites a
#       sheet that already holds human labels
# Reasoning: fp3 asks to check the measure against human labels on at least 20 examples, and
#       the grader is rule-based, so the audit checks the grader. the first version put the
#       verdict in the sheet, which could bias the labeler, so it moved to audit_key.csv.
#       the pilot audit scored 20/20 agreement, cohen's kappa 1.00.
#
# usage:
#   python scripts/sample_for_audit.py results/pilot --n 20 --seed 0   # write the sample
#   python scripts/sample_for_audit.py results/pilot --score           # after labeling
#
# sample: reads every <run>/<model>/episodes.jsonl (last record per episode
# counts), drops crashed episodes (status "error"), and draws n episodes with a
# fixed seed, split evenly across models and, within a model, between graded
# correct and graded wrong. the audit is blind: <run>/audit/audit_sample.csv
# (what the labeler fills in: question, final reply, expected answer, blank
# human_correct / human_notes) and its html traces leave out everything the
# grader decided, which goes to audit_key.csv instead, so the labeler cannot
# be swayed by it. a csv that already holds human labels is never overwritten.
#
# score: joins the filled human_correct column with the key's grader_correct
# and reports agreement, cohen's kappa and every disagreement.

# imports start
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

# path - make `harness` and the trace viewer importable when run as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from harness.logger import read_records  # noqa: E402
from view_trace import render_trace, user_message  # noqa: E402
# imports end


# useful functions start

# columns - the labeler's sheet (blind) and the grader's key, joined on model + episode
COLUMNS = ("model", "episode_id", "task_id", "cell", "question", "final_text", "expected",
           "trace", "human_correct", "human_notes")
KEY_COLUMNS = ("model", "episode_id", "final_answer", "perturbed_answer", "grader_correct",
               "grader_matches_perturbed", "status")
YES = {"yes", "true", "1", "y"}
NO = {"no", "false", "0", "n"}


# --- reading ---------------------------------------------------------------

def model_folder(model: str) -> str:
    # folder - same rule as run_experiment.episodes_path
    return model.replace("/", "_")


def load_run(run_dir: Path) -> list[dict]:
    # read - every model's file; the last record per (model, episode_id) counts
    latest = {}
    for path in sorted(Path(run_dir).glob("*/episodes.jsonl")):
        for record in read_records(path):
            latest[(record["model"], record["episode_id"])] = record
    return list(latest.values())


def yes_no(value: bool) -> str:
    # label - the key uses the same words a labeler types, so parse_label reads both
    return "yes" if value else "no"


def parse_label(value: str | None) -> bool | None:
    # label - yes/no/true/false/1/0 in any case; blank means not labeled yet
    text = (value or "").strip().lower()
    if not text:
        return None
    if text in YES:
        return True
    if text in NO:
        return False
    raise ValueError(f"cannot read label {value!r}; use yes or no")


# --- sampling --------------------------------------------------------------

def split_evenly(total: int, sizes: dict[str, int]) -> dict[str, int]:
    # split - deal one at a time, round robin in sorted order, skipping full groups;
    # a group with too few items gives its share to the others
    quota = {key: 0 for key in sizes}
    while total > 0:
        open_groups = [k for k in sorted(sizes) if quota[k] < sizes[k]]
        if not open_groups:
            break
        for key in open_groups:
            if total == 0:
                break
            quota[key] += 1
            total -= 1
    return quota


def draw_sample(records: list[dict], n: int, seed: int) -> list[dict]:
    # sample - drop crashes, split across models, then correct vs wrong within a model
    rng = random.Random(seed)
    usable = [r for r in records if r.get("status") != "error"]
    by_model: dict[str, list[dict]] = {}
    for record in sorted(usable, key=lambda r: (r["model"], r["episode_id"])):
        by_model.setdefault(record["model"], []).append(record)
    per_model = split_evenly(n, {m: len(rs) for m, rs in by_model.items()})
    picked = []
    for model in sorted(by_model):
        groups = {"correct": [r for r in by_model[model] if r.get("correct")],
                  "wrong": [r for r in by_model[model] if not r.get("correct")]}
        per_group = split_evenly(per_model[model], {g: len(rs) for g, rs in groups.items()})
        chosen = []
        for group in ("correct", "wrong"):
            chosen += rng.sample(groups[group], per_group[group])
        # shuffle - so the labeler does not see all correct rows, then all wrong ones
        rng.shuffle(chosen)
        picked += chosen
    return picked


def audit_row(record: dict, trace: str) -> tuple[dict, dict]:
    # row - what the labeler needs to judge the answer, plus blank label columns;
    # key - what the grader decided, kept out of the labeler's sheet
    ids = {"model": record["model"], "episode_id": record["episode_id"]}
    row = ids | {"task_id": record.get("task_id"), "cell": record.get("cell"),
                 "question": user_message(record) or "", "final_text": record.get("final_text") or "",
                 "expected": record.get("expected") or "", "trace": trace,
                 "human_correct": "", "human_notes": ""}
    key = ids | {"final_answer": record.get("final_answer") or "",
                 "perturbed_answer": record.get("perturbed_answer") or "",
                 "grader_correct": yes_no(record.get("correct")),
                 "grader_matches_perturbed": yes_no(record.get("matches_perturbed")),
                 "status": record.get("status")}
    return row, key


def write_csv(path: Path, columns: tuple, rows: list[dict]) -> None:
    # write - newline="" leaves line endings to the csv module (no blank rows on windows)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    # read - utf-8-sig so a file saved back by a spreadsheet (with a bom) still reads
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def has_labels(path: Path) -> bool:
    # guard - one filled human_correct cell is enough to refuse a resample, so no label is lost
    return path.exists() and any((row.get("human_correct") or "").strip() for row in read_rows(path))


def write_sample(run_dir: Path, n: int = 20, seed: int = 0) -> tuple[Path, list[dict]]:
    """draw the sample, write its blind traces, the sheet and the key; refuses to replace
    human labels. returns the sheet's path and each row joined with its key."""
    audit_dir = Path(run_dir) / "audit"
    csv_path = audit_dir / "audit_sample.csv"
    if has_labels(csv_path):
        raise FileExistsError(f"{csv_path} already has human labels; move it away before resampling")
    records = load_run(run_dir)
    if not records:
        raise FileNotFoundError(f"no <model>/episodes.jsonl files under {run_dir}")
    rows, keys = [], []
    for record in draw_sample(records, n, seed):
        trace = Path("traces") / model_folder(record["model"]) / f"{record['episode_id']}.html"
        (audit_dir / trace).parent.mkdir(parents=True, exist_ok=True)
        (audit_dir / trace).write_text(render_trace(record, blind=True), encoding="utf-8")
        row, key = audit_row(record, trace.as_posix())
        rows.append(row)
        keys.append(key)
    write_csv(csv_path, COLUMNS, rows)
    write_csv(audit_dir / "audit_key.csv", KEY_COLUMNS, keys)
    return csv_path, [row | key for row, key in zip(rows, keys)]


# --- scoring ---------------------------------------------------------------

def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    # kappa - (observed - chance agreement) / (1 - chance); chance uses each
    # rater's own yes rate. None when chance agreement is 1 (both raters gave
    # one and the same label to every row), where kappa is undefined
    n = len(pairs)
    observed = sum(h == g for h, g in pairs) / n
    human_yes = sum(h for h, _ in pairs) / n
    grader_yes = sum(g for _, g in pairs) / n
    chance = human_yes * grader_yes + (1 - human_yes) * (1 - grader_yes)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def score(run_dir: Path) -> str:
    """compare human labels with the grader; returns the report and writes audit_agreement.txt."""
    audit_dir = Path(run_dir) / "audit"
    csv_path, key_path = audit_dir / "audit_sample.csv", audit_dir / "audit_key.csv"
    if not csv_path.exists() or not key_path.exists():
        raise FileNotFoundError(f"no {csv_path} and {key_path.name}; run the sampler first")
    rows = read_rows(csv_path)
    keys = {(k["model"], k["episode_id"]): k for k in read_rows(key_path)}
    labeled = []
    for i, row in enumerate(rows, start=2):  # line 1 is the header
        key = keys.get((row["model"], row["episode_id"]))
        try:
            human = parse_label(row.get("human_correct"))
            grader = parse_label((key or {}).get("grader_correct"))
        except ValueError as exc:
            raise ValueError(f"{csv_path} line {i}: {exc}") from exc
        if human is not None and grader is None:
            raise ValueError(f"{csv_path} line {i}: no grader verdict in {key_path.name}")
        if human is not None:
            labeled.append((row | key, human, grader))
    if not labeled:
        raise ValueError(f"{csv_path} has no human_correct labels yet")
    pairs = [(human, grader) for _, human, grader in labeled]
    agree = sum(h == g for h, g in pairs)
    kappa = cohen_kappa(pairs)
    lines = [f"audit of {csv_path}",
             f"labeled rows: {len(labeled)} of {len(rows)}",
             f"agreement: {agree}/{len(labeled)} ({100 * agree / len(labeled):.1f}%)",
             f"cohen's kappa: {'undefined (one label only)' if kappa is None else f'{kappa:.3f}'}",
             f"disagreements: {len(labeled) - agree}"]
    for row, human, grader in labeled:
        if human != grader:
            lines.append(f"  - model={row['model']} episode={row['episode_id']} "
                         f"final_answer={row['final_answer']!r} expected={row['expected']!r} "
                         f"human={yes_no(human)} grader={yes_no(grader)} notes={row.get('human_notes', '')!r}")
    report = "\n".join(lines) + "\n"
    (audit_dir / "audit_agreement.txt").write_text(report, encoding="utf-8")
    return report

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> None:
    # cli - --score reads the labels; otherwise draw the sample and print how many rows of
    # each model and grade it holds. a known problem exits with one line, not a traceback
    parser = argparse.ArgumentParser(description="sample episodes for a grader audit, or score it")
    parser.add_argument("run_dir", type=Path, help="a results/<run> folder")
    parser.add_argument("--n", type=int, default=20, help="episodes to sample (default 20)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    parser.add_argument("--score", action="store_true", help="score a labeled audit_sample.csv")
    args = parser.parse_args(argv)
    try:
        if args.score:
            print(score(args.run_dir), end="")
            return
        csv_path, rows = write_sample(args.run_dir, args.n, args.seed)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    if len(rows) < args.n:
        print(f"only {len(rows)} usable episodes, sampled all of them")
    counts = {}
    for row in rows:
        key = (row["model"], row["grader_correct"])
        counts[key] = counts.get(key, 0) + 1
    print(f"wrote {len(rows)} rows to {csv_path}")
    for (model, correct), count in sorted(counts.items()):
        print(f"  {model}: grader_correct={correct} x{count}")


if __name__ == "__main__":
    main()

# main function end
