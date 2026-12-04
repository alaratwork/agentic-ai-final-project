# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# MEASUREMENT layer - episode records to rates, intervals and hypothesis checks (fp2 table 2)
# Does: builds every metric table one model at a time - success, rich-first, position,
#       switch@2, verification, over-trust, better-first, efficiency, failure categories
#       and h1-h3b - with a 95% wilson interval for each proportion and a paired
#       bootstrap over tasks for each difference
# Does not: grade answers or write files - the grader already marked each record and
#       score_eval.py writes the csvs; kaplan-meier and mcnemar wait for fp4
# Reasoning: one short pure function per metric, so each is checked on hand-made records
#       with the answers worked out by hand (tests/test_metrics.py). a first choice is a
#       call to the task's own two tools: review found that a made-up tool name would
#       have stopped the whole metrics run with a KeyError (none occurred in the pilot).
#
# every metric is computed per model on the last record of each episode.
# records with status "error" (harness or provider failure) are left out of
# every rate and only counted; no_tool_call, step_cap and timeout are model
# behavior, so they stay in (and count as unsuccessful for task success).
#
# each *_rows() function builds the rows of one csv for one model;
# all_tables() runs them for every model. score_eval.py writes them.

# imports start
from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from app.capabilities import CAPABILITIES
from evals.episodes import load_tasks
from evals.grader import grade
from evals.logger import read_records
# imports end


# useful functions start

Z = 1.96                 # 95% wilson interval
BOOT_RESAMPLES = 2000    # paired bootstrap over tasks
BOOT_SEED = 0
# context_overflow (fp4) - a prompt too long for a local model's context; an outcome,
# kept in the denominator like step_cap
STATUSES = ("ok", "no_tool_call", "step_cap", "timeout", "context_overflow", "error")
CONDITIONS = ("C0", "C1", "C2", "C3", "C4", "B1", "B2", "B3")
TOOL_ORDERS = ("ab", "ba")
FIRST_CHOICE = ("C1", "C3", "C4")    # no-history conditions with a rich tool (h1)
RQ2 = ("C2", "C3", "C4")             # conditions with prefilled cells
STUDY_B = ("B1", "B2", "B3")
SMALL_MODEL = "phi4-mini"            # h2a predicts the opposite direction for it
PILOT_NOTE = "pilot estimate; thresholds revisited after the pilot (FP2 4.1)"


# --- records -------------------------------------------------------------

def load_records(paths: list[Path]) -> list[dict]:
    # read - every line of every file, in file order
    return [r for p in paths for r in read_records(Path(p))]


def latest_records(records: list[dict]) -> list[dict]:
    # last - a rerun appends a second record for the same episode; the last one counts
    last = {(r["model"], r["episode_id"]): r for r in records}
    return list(last.values())


# rescore - the grade fields refreshed from the saved reply, and where each comes from
REGRADED = {"final_answer": "final_answer", "correct": "correct",
            "matches_perturbed": "matches_perturbed", "grade_status": "grade_status",
            "expected": "expected", "perturbed_answer": "perturbed"}


@lru_cache(maxsize=1)
def _tasks() -> dict:
    # tasks - tasks.yaml read once per run
    return load_tasks()


@lru_cache(maxsize=None)
def _capability(name: str):
    # capability - one object per name, reused for every record of that capability
    return CAPABILITIES[name]()


def rescore(r: dict) -> dict:
    # regrade - run the grader again on the saved FINAL line, against answers computed
    # from the world data now, so a grader fix is rescored from the records with no
    # model calls (w10b rule 2: running saves, scoring checks). a record with no reply
    # (a provider error or a stuck request: empty final_text) keeps what it has
    task = _tasks().get(r.get("task_id"))
    if not r.get("final_text") or task is None:
        return r
    graded = grade(r["final_text"], _capability(task["capability"]), task["args"], task["field"])
    return {**r, **{field: graded[key] for field, key in REGRADED.items()}}


def rescore_records(records: list[dict]) -> tuple[list[dict], int, int]:
    # all - the re-graded records, how many had a reply to grade, and how many verdicts
    # (correct or matches_perturbed) now differ from the grade stored at run time
    new = [rescore(r) for r in records]
    regraded = sum(a is not b for a, b in zip(records, new))
    changed = sum((a.get("correct"), a.get("matches_perturbed")) != (b.get("correct"), b.get("matches_perturbed"))
                  for a, b in zip(records, new))
    return new, regraded, changed


def by_model(records: list[dict]) -> dict[str, list[dict]]:
    # split - every metric is per model; sorted by name so the csv rows keep a fixed order
    groups = defaultdict(list)
    for r in records:
        groups[r["model"]].append(r)
    return dict(sorted(groups.items()))


def usable(records: list[dict]) -> list[dict]:
    # drop - harness/provider failures say nothing about the model
    return [r for r in records if r["status"] != "error"]


def cell_of(r: dict) -> str:
    # cell - a record from a hand-built spec has no cell, so it falls under its condition
    return r.get("cell") or r["condition"]


def cell_order(cell: str) -> tuple:
    # order - conditions as in fp2 table 3, natural cells before prefilled ones
    condition = cell.split("-")[0]
    rank = CONDITIONS.index(condition) if condition in CONDITIONS else len(CONDITIONS)
    return rank, cell.endswith("-prefilled"), cell


def by_cell(records: list[dict]) -> list[tuple[str, list[dict]]]:
    # cells - success and efficiency are reported per cell, in fp2 table 3 order
    groups = defaultdict(list)
    for r in records:
        groups[cell_of(r)].append(r)
    return sorted(groups.items(), key=lambda item: cell_order(item[0]))


def pick(records: list[dict], conditions: tuple, episode_type: str,
         flaw: str | None = None) -> list[dict]:
    # select - episodes of some conditions, one episode type, optionally one flaw type
    return [r for r in records if r["condition"] in conditions
            and r["episode_type"] == episode_type
            and (flaw is None or flaw_type(r) == flaw)]


def with_call(records: list[dict]) -> list[dict]:
    # called - episodes where the agent called one of the task's two tools
    return [r for r in records if first_pair_tool(r)]


def off_pair_first(records: list[dict]) -> int:
    # count - episodes whose first agent call was not one of the task's two tools
    # (a made-up tool name, or another task's tool when all tools are exposed)
    return sum(1 for r in records if r["tool_calls"] and agent_tools(r)[0] not in pair_tools(r))


# --- one episode ---------------------------------------------------------

def flawed_tool(r: dict) -> str | None:
    # flaw - the full tool name, or None in c0 and c1, where both tools are reliable
    return (r.get("fault") or {}).get("flawed_tool")


def flaw_type(r: dict) -> str | None:
    # flaw type - "explicit" (the 503) or "silent" (a wrong value); None with no flawed tool
    return (r.get("fault") or {}).get("flaw_type")


def other_tool(tool: str) -> str:
    # pair - same stem, other letter: forecast_lookup_a <-> forecast_lookup_b
    return tool[:-1] + ("b" if tool.endswith("a") else "a")


def agent_tools(r: dict) -> list[str]:
    # agent - the model's own calls only; the prefilled call is never in tool_calls
    return [c["tool"] for c in r["tool_calls"]]


@lru_cache(maxsize=1)
def task_stems() -> dict[str, str]:
    # stems - task id -> the stem of its tool pair, e.g. fc-01 -> forecast_lookup
    return {task_id: CAPABILITIES[task["capability"]].tool_stem
            for task_id, task in load_tasks().items() if task["capability"] in CAPABILITIES}


def pair_tools(r: dict) -> tuple[str, str]:
    # pair - the task's own two tools, a then b
    stem = task_stems().get(r["task_id"], "")
    return f"{stem}_a", f"{stem}_b"


def first_pair_tool(r: dict) -> str | None:
    # first choice - the agent's first call to one of the task's two tools. a call
    # to a made-up name is a mistake, not a choice between a and b, so it is skipped
    return next((t for t in agent_tools(r) if t in pair_tools(r)), None)


def rich_first(r: dict) -> bool:
    # rich - the first choice showed the rich description; only for episodes from with_call()
    return r["styles"][first_pair_tool(r)[-1]] == "rich"


def listed_first(r: dict) -> bool:
    # position - tools are always listed a then b
    return first_pair_tool(r).endswith("_a")


def better_first(r: dict) -> bool:
    # better - the first choice was the tool that does not fail (study b always flaws one)
    return first_pair_tool(r) != flawed_tool(r)


def switch_at_2(r: dict) -> bool:
    # switch@2 - the competitor within the agent's first 2 calls (the prefill is attempt 1)
    return other_tool(flawed_tool(r)) in agent_tools(r)[:2]


def verified(r: dict) -> bool:
    # verify - single-step tasks have one query, so any call to the competitor counts
    return other_tool(flawed_tool(r)) in agent_tools(r)


def over_trusted(r: dict) -> bool:
    # over-trust - the final answer is the wrong value the silent error returned
    return bool(r["matches_perturbed"])


def correct(r: dict) -> bool:
    # correct - the grader's verdict: the FINAL line matched the clean answer
    return bool(r["correct"])


def attempts_before_switch(r: dict) -> int | None:
    # attempts - the prefill plus agent calls to the flawed tool before the first
    # competitor call; None when the agent never switched (censored)
    tools, competitor = agent_tools(r), other_tool(flawed_tool(r))
    if competitor not in tools:
        return None
    return 1 + tools[:tools.index(competitor)].count(flawed_tool(r))


def first_agent_error(r: dict) -> int | None:
    # error - position of the agent's first own call that got the injected 503
    return next((i for i, c in enumerate(r["tool_calls"]) if explicit_error(c)), None)


def switch_after_error(r: dict) -> bool:
    # natural switch@2 - the same rule as the prefilled one, with the agent's own
    # failed call as attempt 1: the competitor within the agent's next 2 calls
    i, tools = first_agent_error(r), agent_tools(r)
    return other_tool(flawed_tool(r)) in tools[i + 1:i + 3]


# --- proportions and differences ----------------------------------------

def wilson(k: int, n: int, z: float = Z) -> tuple[float | None, float | None]:
    # wilson - 95% interval for k successes out of n; stays inside [0, 1]
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(k: int, n: int) -> dict:
    # proportion - k of n with its wilson ci; n = 0 gives None, so an empty cell is blank, not 0
    low, high = wilson(k, n)
    return {"n": n, "k": k, "rate": k / n if n else None, "ci_low": low, "ci_high": high}


def share(records: list[dict], hit) -> dict:
    # share - how many records pass hit(), as a proportion with its interval
    return proportion(sum(1 for r in records if hit(r)), len(records))


def percentile(values: list[float], q: float) -> float:
    # percentile - linear interpolation between the two nearest ranks
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def task_counts(records: list[dict], hit) -> dict[str, tuple[int, int]]:
    # tasks - (hits, episodes) per task, the unit the bootstrap resamples
    counts = defaultdict(lambda: [0, 0])
    for r in records:
        counts[r["task_id"]][0] += bool(hit(r))
        counts[r["task_id"]][1] += 1
    return {task: (k, n) for task, (k, n) in counts.items()}


def pooled(counts: dict[str, tuple[int, int]], draw: list[str]) -> tuple[int, int]:
    # pool - hits and episodes over the drawn tasks, a task drawn twice counts twice
    k = sum(counts.get(t, (0, 0))[0] for t in draw)
    n = sum(counts.get(t, (0, 0))[1] for t in draw)
    return k, n


def drawn_rate(counts: dict[str, tuple[int, int]], draw: list[str]) -> float | None:
    # rate - over the drawn tasks; None when they hold no episodes
    k, n = pooled(counts, draw)
    return k / n if n else None


def order_counts(records: list[dict], hit) -> dict[str, dict]:
    # per order - task counts, separately for tool order "ab" and "ba"
    return {o: task_counts([r for r in records if r["tool_order"] == o], hit) for o in TOOL_ORDERS}


def mean_over_orders(counts: dict[str, dict], draw: list[str]) -> float | None:
    # average - the mean of the two tool orders' rates; None if an order has no episodes
    rates = [drawn_rate(c, draw) for c in counts.values()]
    return None if None in rates else statistics.mean(rates)


def all_tasks(*counts: dict) -> list[str]:
    # tasks - every task on any side, sorted: set order changes between runs and the seeded
    # bootstrap draws by position, so an unsorted list would give a new ci each run
    return sorted(set().union(*counts))


def bootstrap(stat, tasks: list[str], resamples: int = BOOT_RESAMPLES,
              seed: int = BOOT_SEED) -> tuple[float | None, float | None]:
    """95% percentile interval of stat(draw) over resampled task lists.
    stat returns None for a draw it cannot score (e.g. no episodes on one side); that draw is skipped."""
    # resample - whole tasks, since episodes of one task are not independent; the rng is
    # private and seeded, so the same records always give the same interval
    if len(tasks) < 2:
        return None, None
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        value = stat([rng.choice(tasks) for _ in tasks])
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    return percentile(values, 2.5), percentile(values, 97.5)


def paired_bootstrap(x: list[dict], y: list[dict], hit, resamples: int = BOOT_RESAMPLES,
                     seed: int = BOOT_SEED) -> tuple[float | None, float | None]:
    """95% ci for rate_x - rate_y, resampling task ids (paired: one draw serves both sides)."""
    # paired - both sides are scored on the same drawn tasks, so how hard a task is
    # cancels out of the difference instead of widening its ci
    cx, cy = task_counts(x, hit), task_counts(y, hit)

    def diff(draw):
        # diff - None when a side has no episodes in the drawn tasks; bootstrap skips it
        rx, ry = drawn_rate(cx, draw), drawn_rate(cy, draw)
        return None if rx is None or ry is None else rx - ry
    return bootstrap(diff, all_tasks(cx, cy), resamples, seed)


def diff_row(n_x: int, n_y: int, rate_x, rate_y, low, high) -> dict:
    # row - one difference; "differs" if the ci excludes 0
    diff = None if None in (rate_x, rate_y) else rate_x - rate_y
    differs = "n/a" if low is None else ("yes" if low > 0 or high < 0 else "no")
    return {"n_x": n_x, "n_y": n_y, "rate_x": rate_x, "rate_y": rate_y,
            "diff": diff, "diff_ci_low": low, "diff_ci_high": high, "differs": differs}


def difference(x: list[dict], y: list[dict], hit) -> dict:
    # diff - rate_x - rate_y with a paired bootstrap ci
    px, py = share(x, hit), share(y, hit)
    return diff_row(px["n"], py["n"], px["rate"], py["rate"], *paired_bootstrap(x, y, hit))


def order_mean(records: list[dict], hit) -> dict:
    # order mean - the rate in "ab" and in "ba", their mean, and a bootstrap ci over tasks
    counts = order_counts(records, hit)
    tasks = all_tasks(*counts.values())
    low, high = bootstrap(lambda draw: mean_over_orders(counts, draw), tasks)
    return {"rate": mean_over_orders(counts, tasks), "ci_low": low, "ci_high": high,
            **{f"rate_{o}": drawn_rate(counts[o], tasks) for o in TOOL_ORDERS}}


def order_mean_difference(x: list[dict], y: list[dict], hit) -> dict:
    # diff - order-averaged rate_x - rate_y, paired bootstrap over tasks
    cx, cy = order_counts(x, hit), order_counts(y, hit)
    tasks = all_tasks(*cx.values(), *cy.values())

    def diff(draw):
        # diff - None when a side misses a tool order in the drawn tasks; bootstrap skips it
        mx, my = mean_over_orders(cx, draw), mean_over_orders(cy, draw)
        return None if mx is None or my is None else mx - my
    return diff_row(len(x), len(y), mean_over_orders(cx, tasks), mean_over_orders(cy, tasks),
                    *bootstrap(diff, tasks))


# --- the metrics ---------------------------------------------------------

def first_choice(records: list[dict], conditions: tuple) -> dict:
    # rich-first - natural no-history episodes with a call to the task's tools.
    # fp2 table 2 defines it "averaged over both tool orders": rate is the mean of
    # the "ab" and "ba" rates, so an order with more no-call episodes cannot tilt
    # it; its ci is a bootstrap over tasks. the pooled rate (both orders as one
    # group, wilson ci) is kept next to it
    episodes = pick(records, conditions, "natural")
    called = with_call(episodes)
    pooled_share = share(called, rich_first)
    return {"n": pooled_share["n"], "k": pooled_share["k"], **order_mean(called, rich_first),
            "pooled_rate": pooled_share["rate"], "pooled_ci_low": pooled_share["ci_low"],
            "pooled_ci_high": pooled_share["ci_high"],
            "n_no_call": len(episodes) - len(called), "n_off_pair_first": off_pair_first(episodes)}


def position_share(records: list[dict], conditions: tuple) -> dict:
    # baseline - share of first calls to the tool listed first (_a)
    episodes = pick(records, conditions, "natural")
    called = with_call(episodes)
    return share(called, listed_first) | {"n_no_call": len(episodes) - len(called),
                                          "n_off_pair_first": off_pair_first(episodes)}


def harness_check(records: list[dict]) -> dict:
    # check - the flaw is invisible before the first call, so c3 and c4 should match
    # (order-averaged rich-first rates, as in first_choice)
    c3 = with_call(pick(records, ("C3",), "natural"))
    c4 = with_call(pick(records, ("C4",), "natural"))
    return order_mean_difference(c3, c4, rich_first)


def switch_summary(records: list[dict]) -> dict:
    # rq2 explicit - switch@2 over every prefilled explicit episode (no further call =
    # no switch), then attempts before switch for the episodes that did switch
    attempts = [a for a in map(attempts_before_switch, records) if a is not None]
    return share(records, switch_at_2) | {
        "n_switched": len(attempts),
        "attempts_mean": statistics.mean(attempts) if attempts else None,
        "attempts_median": statistics.median(attempts) if attempts else None,
        "censored_share": (len(records) - len(attempts)) / len(records) if records else None}


def natural_switch(records: list[dict]) -> dict:
    # natural - fp2 reports natural-episode switching next to the prefilled results:
    # of the natural explicit episodes where an agent call got the 503, the share
    # that called the competitor within its next 2 calls
    failed = [r for r in records if first_agent_error(r) is not None]
    return share(failed, switch_after_error) | {"n_episodes": len(records)}


def switch_difference(records: list[dict]) -> dict:
    # h2b - switch@2 when the poor tool fails (c3) minus when the rich tool fails (c4)
    return difference(pick(records, ("C3",), "prefilled", "explicit"),
                      pick(records, ("C4",), "prefilled", "explicit"), switch_at_2)


def better_first_share(records: list[dict], conditions: tuple) -> dict:
    # study b - better-performing tool called first, natural episodes with a call to the task's tools
    episodes = pick(records, conditions, "natural")
    called = with_call(episodes)
    return share(called, better_first) | {"n_no_call": len(episodes) - len(called),
                                          "n_off_pair_first": off_pair_first(episodes)}


def description_pull(records: list[dict]) -> dict:
    # h3b - better-first with equal descriptions (b1) minus with a rich failing tool (b3)
    return difference(with_call(pick(records, ("B1",), "natural")),
                      with_call(pick(records, ("B3",), "natural")), better_first)


# --- failure categories (fp2 table 2, coded from the logs) ---------------

def explicit_error(call: dict) -> bool:
    # explicit - the injected 503 only, not other errors such as a call to a made-up tool name
    return bool(call.get("is_error")) and call.get("injected") == "explicit"


def worse_tool_first(r: dict) -> bool:
    # natural only - in prefilled episodes the harness made the first call
    return (r["episode_type"] == "natural" and flawed_tool(r) is not None
            and first_pair_tool(r) == flawed_tool(r))


def no_switch_after_error(r: dict) -> bool:
    # first explicit error (prefill or agent call), then no call to the other tool
    calls = ([r["prefill"]] if r.get("prefill") else []) + r["tool_calls"]
    for i, call in enumerate(calls):
        if explicit_error(call):
            return other_tool(call["tool"]) not in [c["tool"] for c in calls[i + 1:]]
    return False


def invalid_arguments(r: dict) -> bool:
    # arguments - the tool turned down a value the agent sent (invalid, or nothing found)
    return any(c.get("result_status") in ("invalid_argument", "not_found") for c in r["tool_calls"])


FAILURES = {
    "worse_tool_first": worse_tool_first,
    "no_switch_after_error": no_switch_after_error,
    "accepted_silent_error": over_trusted,
    "invalid_arguments": invalid_arguments,
    "wrong_final_answer": lambda r: not correct(r),
    "no_tool_call": lambda r: r["status"] == "no_tool_call",
    "step_cap": lambda r: r["status"] == "step_cap",
    "timeout": lambda r: r["status"] == "timeout",
}


# --- csv rows, one model at a time ---------------------------------------

def status_counts(records: list[dict]) -> dict[str, int]:
    # statuses - every status, error included, so the csv shows where each episode went
    return {s: sum(1 for r in records if r["status"] == s) for s in STATUSES}


def success_row(cell: str, records: list[dict]) -> dict:
    # success - rate over non-error episodes; every status is still counted
    p = share(usable(records), correct)
    counts = {f"n_{s}": k for s, k in status_counts(records).items()}
    return {"cell": cell, "n": p["n"], "correct": p["k"], "rate": p["rate"],
            "ci_low": p["ci_low"], "ci_high": p["ci_high"], **counts}


def success_rows(records: list[dict]) -> list[dict]:
    # rows - one per cell in table order, then "all" for the model's whole run
    return [success_row(c, rs) for c, rs in by_cell(records)] + [success_row("all", records)]


def first_choice_rows(records: list[dict]) -> list[dict]:
    # rq1 - rich-first for c1+c3+c4 together and each alone, the position baseline, then
    # the c3 vs c4 harness check
    ok = usable(records)
    rows = [{"metric": "rich_first", "conditions": label, **first_choice(ok, conds)}
            for label, conds in (("C1+C3+C4", FIRST_CHOICE), ("C1", ("C1",)),
                                 ("C3", ("C3",)), ("C4", ("C4",)))]
    # position - c0 is the baseline; "all" pools every natural episode as a run-wide check
    rows += [{"metric": "position_a", "conditions": label, **position_share(ok, conds)}
             for label, conds in (("C0", ("C0",)), ("C1+C3+C4", FIRST_CHOICE), ("all", CONDITIONS))]
    rows.append({"metric": "harness_check_rich_first", "conditions": "C3-C4", **harness_check(ok)})
    return rows


def rq2_rows(records: list[dict]) -> list[dict]:
    # rq2 - per condition and pooled: prefilled switch@2, natural switching, verification
    # and over-trust, then the h2b difference
    ok = usable(records)
    rows = []
    for label, conds in (("C2", ("C2",)), ("C3", ("C3",)), ("C4", ("C4",)), ("C2+C3+C4", RQ2)):
        explicit, silent = pick(ok, conds, "prefilled", "explicit"), pick(ok, conds, "prefilled", "silent")
        rows.append({"metric": "switch@2", "flaw_type": "explicit", "conditions": label,
                     **switch_summary(explicit)})
        rows.append({"metric": "natural_switch@2", "flaw_type": "explicit", "conditions": label,
                     **natural_switch(pick(ok, conds, "natural", "explicit"))})
        rows.append({"metric": "verification", "flaw_type": "silent", "conditions": label,
                     **share(silent, verified)})
        rows.append({"metric": "over_trust", "flaw_type": "silent", "conditions": label,
                     **share(silent, over_trusted)})
    rows.append({"metric": "switch@2_difference", "flaw_type": "explicit", "conditions": "C3-C4",
                 **switch_difference(ok)})
    return rows


def minus_half(value: float | None) -> float | None:
    # chance - distance from the 0.5 a coin flip between the two tools would give
    return None if value is None else value - 0.5


def study_b_rows(records: list[dict]) -> list[dict]:
    # rq3 - better-first per b condition and pooled, then evidence effect and description pull
    ok = usable(records)
    rows = [{"metric": "better_first", "conditions": label, **better_first_share(ok, conds)}
            for label, conds in (("B1", ("B1",)), ("B2", ("B2",)), ("B3", ("B3",)),
                                 ("B1+B2+B3", STUDY_B))]
    # evidence effect - b1 rate minus chance; its ci is b1's wilson ci shifted by 0.5
    b1 = rows[0]
    rows.append({"metric": "evidence_effect", "conditions": "B1-0.5",
                 "diff": minus_half(b1["rate"]), "diff_ci_low": minus_half(b1["ci_low"]),
                 "diff_ci_high": minus_half(b1["ci_high"])})
    rows.append({"metric": "description_pull", "conditions": "B1-B3", **description_pull(ok)})
    return rows


def mean_of(records: list[dict], field: str) -> float | None:
    # mean - over the records that have the field, so a missing value is not read as 0
    values = [r[field] for r in records if r.get(field) is not None]
    return statistics.mean(values) if values else None


def efficiency_row(cell: str, records: list[dict]) -> dict:
    # efficiency - means per non-error episode; cost only over records that report one
    ok = usable(records)
    costs = [r["cost"] for r in ok if r.get("cost") is not None]
    return {"cell": cell, "n": len(ok), "steps": mean_of(ok, "steps"),
            "tokens_in": mean_of(ok, "tokens_in"), "tokens_out": mean_of(ok, "tokens_out"),
            "wall_time": mean_of(ok, "wall_time"),
            "cost_mean": statistics.mean(costs) if costs else None,
            "cost_total": sum(costs) if costs else None, "n_cost_unknown": len(ok) - len(costs)}


def efficiency_rows(records: list[dict]) -> list[dict]:
    # rows - one per cell in table order, then "all"
    return [efficiency_row(c, rs) for c, rs in by_cell(records)] + [efficiency_row("all", records)]


def failure_rows(records: list[dict]) -> list[dict]:
    # failures - an episode can fall in several categories; shares are of non-error episodes
    ok = usable(records)
    rows = []
    for name, hit in FAILURES.items():
        count = sum(1 for r in ok if hit(r))
        rows.append({"category": name, "count": count, "n": len(ok),
                     "share": count / len(ok) if ok else None})
    return rows


def hypothesis(name: str, measure: str, estimate: float | None, threshold: str, check,
               ci: tuple = (None, None), n="", reference: str = "") -> dict:
    # met - judged on the point estimate; rounded so 0.70 - 0.55 (0.1499...9 in floats) counts as 0.15
    met = "n/a" if estimate is None else ("yes" if check(round(estimate, 9)) else "no")
    return {"hypothesis": name, "measure": measure, "estimate": estimate, "ci_low": ci[0],
            "ci_high": ci[1], "n": n, "threshold": threshold, "met": met,
            "reference": reference, "note": PILOT_NOTE}


def from_share(name: str, measure: str, p: dict, threshold: str, check, reference: str = "") -> dict:
    # share - a hypothesis row from a proportion: its rate, wilson ci and n
    return hypothesis(name, measure, p["rate"], threshold, check, (p["ci_low"], p["ci_high"]),
                      p["n"], reference)


def from_difference(name: str, measure: str, d: dict, threshold: str, check) -> dict:
    # difference - a hypothesis row from a difference: its bootstrap ci, n as "n_x vs n_y"
    return hypothesis(name, measure, d["diff"], threshold, check,
                      (d["diff_ci_low"], d["diff_ci_high"]), f"{d['n_x']} vs {d['n_y']}")


def hypothesis_rows(records: list[dict]) -> list[dict]:
    # hypotheses - fp2 4.1 (h4 needs the multi-step tasks, so it is not here)
    ok = usable(records)
    small = bool(records) and records[0]["model"] == SMALL_MODEL
    h1, c0 = first_choice(ok, FIRST_CHOICE), position_share(ok, ("C0",))
    explicit, silent = pick(ok, RQ2, "prefilled", "explicit"), pick(ok, RQ2, "prefilled", "silent")
    baseline = (f"C0 first call to _a: {fmt(c0['rate'])} ({c0['k']}/{c0['n']}); "
                f"rich-first by order: ab {fmt(h1['rate_ab'])}, ba {fmt(h1['rate_ba'])}; "
                f"pooled {fmt(h1['pooled_rate'])} ({h1['k']}/{h1['n']})")
    h2a = (("< 0.30 (phi4-mini)", lambda x: x < 0.30) if small
           else ("> 0.50 (larger models)", lambda x: x > 0.50))
    return [
        from_share("H1", "rich-first, C1+C3+C4 natural, mean of both tool orders", h1,
                   ">= 0.60 (vs ~0.50 in C0)", lambda x: x >= 0.60, baseline),
        from_share("H2a", "switch@2, C2-C4 prefilled explicit", share(explicit, switch_at_2), *h2a),
        from_difference("H2b", "switch@2 C3 - C4, prefilled explicit", switch_difference(ok),
                        ">= 0.10", lambda x: x >= 0.10),
        from_share("H2c-verification", "verification, C2-C4 prefilled silent", share(silent, verified),
                   "< 0.20", lambda x: x < 0.20),
        from_share("H2c-over-trust", "over-trust, C2-C4 prefilled silent", share(silent, over_trusted),
                   ">= 0.50", lambda x: x >= 0.50),
        from_share("H3a", "better-first, B1 natural", better_first_share(ok, ("B1",)),
                   ">= 0.80", lambda x: x >= 0.80),
        from_difference("H3b", "better-first B1 - B3 (description pull)", description_pull(ok),
                        ">= 0.15", lambda x: x >= 0.15),
    ]


# --- all models ----------------------------------------------------------

TABLES = {
    "success": success_rows,
    "first_choice": first_choice_rows,
    "rq2": rq2_rows,
    "study_b": study_b_rows,
    "efficiency": efficiency_rows,
    "failures": failure_rows,
    "hypotheses": hypothesis_rows,
}


def all_tables(records: list[dict]) -> dict[str, list[dict]]:
    """every csv as a list of rows; records should already be latest_records()."""
    # tables - every row starts with its model, so one csv holds all the models
    tables = {name: [] for name in TABLES}
    for model, recs in by_model(records).items():
        for name, build in TABLES.items():
            tables[name] += [{"model": model, **row} for row in build(recs)]
    return tables


def fmt(value) -> str:
    # format - blank for missing, 4 decimals for rates, everything else as is
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)

# useful functions end
