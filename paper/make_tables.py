# file:     paper/make_tables.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# purpose:  writes the paper's latex tables from the metric csvs that score_eval.py makes
# updated:  2026-12-14
#
# usage (from the repo root, after score_eval.py results/fp4):
#   python paper/make_tables.py results/fp4/metrics paper/sections
#
# every number in a table comes from a csv; nothing is typed in by hand. a cell is
# bold when its hypothesis holds for that model (met = yes in the csv).

# imports start
from __future__ import annotations

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
# imports end


# useful functions start

MODELS = ("phi4-mini", "deepseek-v4-flash", "qwen3.8-27b", "gpt-oss-20b",
          "qwen3-14b", "gpt-oss-120b", "mistral-small-3.2")
SHORT = {"phi4-mini": "phi-4-mini", "deepseek-v4-flash": "DeepSeek", "qwen3.8-27b": "Qwen3.8",
         "gpt-oss-20b": "oss-20b", "qwen3-14b": "Qwen3-14B", "gpt-oss-120b": "oss-120b",
         "mistral-small-3.2": "Mistral"}
LONG = {"phi4-mini": "phi-4-mini", "deepseek-v4-flash": "DeepSeek V4 Flash",
        "qwen3.8-27b": "Qwen3.8-27B", "gpt-oss-20b": "gpt-oss-20b", "qwen3-14b": "Qwen3-14B",
        "gpt-oss-120b": "gpt-oss-120b", "mistral-small-3.2": "Mistral Small 3.2"}

# rows - (csv, hypothesis key, label, threshold) in the order the paper reads them
HYP_ROWS = (
    ("hypotheses", "H1", "H1 rich tool first, $N{=}2$", r"$\geq$ .60"),
    ("hypotheses", "H2a", "H2a switch@2 after an error", r"$>$ .50"),
    ("hypotheses", "H2b", "H2b switch@2, C3 $-$ C4", r"$\geq$ .10"),
    ("hypotheses", "H2c-verification", "H2c verification, silent", r"$<$ .20"),
    ("hypotheses", "H2c-over-trust", "H2c over-trust, silent", r"$\geq$ .50"),
    ("hypotheses", "H3a", "H3a better tool first, B1", r"$\geq$ .80"),
    ("hypotheses", "H3b", "H3b B1 $-$ B3", r"$\geq$ .15"),
    ("fp4_hypotheses", "H4 (n=10)", "H4 earlier-listed, $N{=}10$", r"$\geq$ .70"),
    ("fp4_hypotheses", "H4 (n=20)", "H4 earlier-listed, $N{=}20$", r"$\geq$ .70"),
    ("fp4_hypotheses", "H4 (n=50)", "H4 earlier-listed, $N{=}50$", r"$\geq$ .70"),
    ("fp4_hypotheses", "H4b", "H4b earlier-listed, earlier is \\_b", r"$\geq$ .70"),
    ("fp4_hypotheses", "H5a", "H5a hit rate, $N{=}10$ $-$ 50", r"$\geq$ .10"),
    ("fp4_hypotheses", "H5b", "H5b hit rate, no slot 1 $-$ rest", r"$<$ 0"),
    ("fp4_hypotheses", "H6", "H6 description effect, $N{=}50$", r"$\geq$ .10"),
    ("fp4_hypotheses", "H6-vs-2", "H6 effect, $N{=}50$ $-$ 2", r"$>$ 0"),
    ("fp4_hypotheses", "H7 (B1)", "H7 note effect (B1), $N{=}50$", r"$\geq$ .15"),
    ("fp4_hypotheses", "H7-vs-2 (B1)", "H7 effect, $N{=}50$ $-$ 2", r"$>$ 0"),
    ("fp4_hypotheses", "H8 (n=2)", "H8 warning on verification, $N{=}2$", r"$\geq$ .20"),
    ("fp4_hypotheses", "H8 (n=20)", "H8 warning on verification, $N{=}20$", r"$\geq$ .20"),
)


def read(metrics: Path, name: str) -> list[dict]:
    # rows - one csv from score_eval.py
    with open(metrics / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(value: str | None, signed: bool = False) -> str:
    # number - two decimals without the leading zero, as in the text; blank stays a dash
    if value in (None, ""):
        return "--"
    x = float(value)
    # round half up on the csv's own digits, so 0.5850 prints as .59 (float formatting gives .58)
    r = Decimal(value.strip().lstrip("-")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    s = f"{r}".lstrip("0") if r < 1 else f"{r}"
    if x < 0 and s.strip(".0"):
        return f"$-${s}"
    return f"+{s}" if signed and s.strip(".0") else s


def hypothesis_table(metrics: Path) -> str:
    # table 3 - every hypothesis, one column per model, bold where it holds
    found = {}
    for name in ("hypotheses", "fp4_hypotheses"):
        for r in read(metrics, name):
            found[(name, r["hypothesis"], r["model"])] = r
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.8pt}",
             r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             "Hypothesis & Holds if & " + " & ".join(SHORT[m] for m in MODELS) + r" \\",
             r"\midrule"]
    for i, (csv_name, key, label, threshold) in enumerate(HYP_ROWS):
        if i in (7, 13):
            lines.append(r"\midrule")
        signed = "$-$" in label or key in ("H6", "H7 (B1)", "H8 (n=2)", "H8 (n=20)")
        cells = []
        for m in MODELS:
            r = found.get((csv_name, key, m))
            if r is None:
                cells.append("--")
                continue
            cell = num(r["estimate"], signed)
            cells.append(rf"\textbf{{{cell}}}" if r["met"] == "yes" else cell)
        lines.append(f"{label} & {threshold} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Every pre-registered hypothesis on every model. Bold: the hypothesis holds"
              r" (the estimate meets the threshold and, for a difference, its 95\% interval"
              r" excludes 0). H1 to H3 are tested on E1 ($N{=}2$), H4 to H8 on E2 to E4."
              r" Intervals and denominators are in Appendix~\ref{app:full}.}",
              r"\label{tab:hyp}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def letter_table(metrics: Path) -> str:
    # table 4 (exploratory) - slot or name: the earlier-listed share against the share to _a
    pos = {(r["model"], r["n_tools"]): r for r in read(metrics, "fp4_position")}
    exp = {(r["model"], r["measure"], r["n_tools"]): r for r in read(metrics, "fp4_exploratory")}
    hyp = {(r["model"], r["hypothesis"]): r for r in read(metrics, "fp4_hypotheses")}
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{earlier-listed} & \multicolumn{3}{c}{named \tool{\_a}} & \_b \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & 10 & 20 & 50 & 10 & 20 & 50 & earlier \\", r"\midrule"]
    for m in MODELS:
        earlier = [num(pos.get((m, n), {}).get("earlier_share")) for n in ("10", "20", "50")]
        named = [num(exp.get((m, "named_a_first", n), {}).get("rate")) for n in ("10", "20", "50")]
        b = num(hyp.get((m, "H4b"), {}).get("estimate"))
        lines.append(f"{LONG[m]} & " + " & ".join(earlier + named + [b]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Slot or name, C0 (poor/poor), among first calls to a relevant tool."
              r" Earlier-listed: the call went to the relevant tool in the lower slot."
              r" Named \tool{\_a}: it went to \tool{\_a}, which is the earlier tool in exactly"
              r" half of the episodes. Last column: earlier-listed share when the earlier tool"
              r" is \tool{\_b}, $N \geq 10$ (H4b). A model that follows the slot scores high on"
              r" the left and in the last column; one that follows the name scores high in the"
              r" middle and low in the last column. Exploratory, except H4 and H4b.}",
              r"\label{tab:letter}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def full_tables(metrics: Path) -> str:
    # appendix - every hypothesis row with its interval and n, one block per model
    rows = read(metrics, "hypotheses") + read(metrics, "fp4_hypotheses")
    out = []
    for m in MODELS:
        mine = [r for r in rows if r["model"] == m]
        if not mine:
            continue
        out += [r"\begin{table*}[p]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular}{@{}lp{5.8cm}rlrp{2.2cm}l@{}}", r"\toprule",
                r"Hyp. & Measure & Estimate & 95\% CI & $n$ & Threshold & Holds \\", r"\midrule"]
        for r in mine:
            ci = (f"{num(r['ci_low'])} to {num(r['ci_high'])}"
                  if r["ci_low"] not in ("", None) else "--")
            measure = r["measure"].replace("_", r"\_").replace("%", r"\%")
            threshold = (r["threshold"].replace(">=", r"$\geq$").replace("<", r"$<$")
                         .replace(">", r"$>$").replace("~", r"$\sim$"))
            out.append(f"{r['hypothesis']} & {measure} & {num(r['estimate'])} & {ci} & {r['n']}"
                       f" & {threshold} & {r['met']} \\\\")
        out += [r"\bottomrule", r"\end{tabular}",
                rf"\caption{{All hypothesis checks for {LONG[m]}, with 95\% intervals (Wilson for"
                r" a proportion, paired task bootstrap for a difference).}", r"\end{table*}", ""]
    return "\n".join(out) + "\n"


def status_table(runs: Path) -> str:
    # appendix - episode outcomes and task success per model, from the records' statuses
    import json
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Model & ok & no call & cap & ctx & error & \$ \\", r"\midrule"]
    for m in MODELS:
        latest = {}
        path = runs / m / "episodes.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            latest[r["episode_id"]] = r
        st = [r["status"] for r in latest.values()]
        cost = sum(r.get("cost") or 0 for r in latest.values())
        lines.append(f"{LONG[m]} & {st.count('ok'):,} & {st.count('no_tool_call'):,} & "
                     f"{st.count('step_cap'):,} & {st.count('context_overflow'):,} & "
                     f"{st.count('error'):,} & {cost:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Final status of the 3,920 episodes per model. Cost is what the provider"
              r" reported for the final record of each episode (\$); phi-4-mini ran locally. No call:"
              r" a reply without a structured tool call; cap: the 10-step cap; ctx: the conversation"
              r" outgrew the context window.}",
              r"\label{tab:status}", r"\end{table}"]
    return "\n".join(lines) + "\n"

# useful functions end


def main(argv: list[str]) -> int:
    metrics, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_hyp.tex").write_text(hypothesis_table(metrics), encoding="utf-8")
    (out / "tab_letter.tex").write_text(letter_table(metrics), encoding="utf-8")
    (out / "tab_full.tex").write_text(full_tables(metrics), encoding="utf-8")
    (out / "tab_status.tex").write_text(status_table(metrics.parent), encoding="utf-8")
    print(f"wrote 4 tables to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
