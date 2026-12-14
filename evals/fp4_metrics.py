# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# METRIC layer - fp4's measures and hypothesis checks (h4 to h8), from saved records only
# Does: classifies each episode's first call (role 1, role 2, look-alike, irrelevant,
#       none), then computes the earlier-listed share, the relevant hit rate, the
#       description and note effects by toolset size, the warning's effect on checking,
#       the single-tool equivalence test, the logistic trend in toolset size, and the
#       h4 to h8 table - each per model, with intervals - plus a table of exploratory
#       measures the results raised (slot or name, and checks made up front), kept
#       apart from the hypotheses so the paper can label them as exploratory
# Does not: call a model or the runner (tests/test_layout.py checks this), or compute
#       fp2's tables - metrics.py does those, from the 2-tool, no-warning episodes only
# Reasoning: every measure and threshold is the one docs/fp4_design.md fixed before the
#       runs. intervals reuse metrics.py's wilson and paired task bootstrap, so fp2 and
#       fp4 numbers are computed the same way. a 2-tool episode in order "ab" is layout
#       FL (role 1 first) and in "ba" layout LF, so n=2 sits on the same axis as 10 to 50.

# imports start
from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache

from evals.episodes import load_tasks
from evals.metrics import (agent_tools, all_tasks, bootstrap, by_model, difference, drawn_rate,
                           over_trusted, pair_tools, share, task_counts, usable, verified)
from evals.toolsets import kind_of
# imports end


# useful functions start

SIZES = (2, 10, 20, 50)
WITH_SLOT_ONE = ("FM", "MF", "FL", "LF")     # a relevant tool sits in slot 1
WITHOUT_SLOT_ONE = ("ML", "LM")


# --- one episode -------------------------------------------------------------

def is_fp2(r: dict) -> bool:
    # fp2 - a 2-tool, no-warning episode with the pair shown; the only kind fp2's tables read
    return (r.get("n_tools", 2) == 2 and r.get("prompt_variant", "none") == "none"
            and r.get("tool_exposure") in (None, "task_pairs"))


def is_fp4(r: dict) -> bool:
    # fp4 - a larger toolset, the warning, or a single-tool baseline
    return (r.get("n_tools", 2) > 2 or r.get("prompt_variant", "none") != "none"
            or r.get("tool_exposure") == "single")


def layout_of(r: dict) -> str | None:
    # layout - set for a toolset; at 2 tools order "ab" lists role 1 first (FL), "ba" last (LF)
    if r.get("n_tools", 2) > 2:
        return r.get("layout")
    return "FL" if r["tool_order"] == "ab" else "LF"


def role_tools(r: dict) -> tuple[str, str]:
    # roles - role 1 is conditions.yaml's tool a (rich in c1 and b3, flawed in c2 and b1)
    a, b = pair_tools(r)
    return (a, b) if r["tool_order"] == "ab" else (b, a)


def listing(r: dict) -> list[str]:
    # listing - the tools as shown; fp2 records from before fp4 list a then b
    return r.get("tool_list") or list(pair_tools(r))


def first_call(r: dict) -> str | None:
    # first - the agent's own first call, whatever tool it named
    tools = agent_tools(r)
    return tools[0] if tools else None


def category(r: dict) -> str:
    # category - what the first call went to: role1, role2, overlapping, irrelevant or none
    tool = first_call(r)
    if tool is None:
        return "none"
    role1, role2 = role_tools(r)
    if tool == role1:
        return "role1"
    if tool == role2:
        return "role2"
    # other - a look-alike of the task's capability, or anything else (a made-up name too)
    return "overlapping" if kind_of(tool, task_capability(r["task_id"])) == "overlapping" else "irrelevant"


@lru_cache(maxsize=None)
def task_capability(task_id: str) -> str:
    # capability - the task's own capability, from the task file
    return load_tasks()[task_id]["capability"]


def earlier_tool(r: dict) -> str:
    # earlier - the relevant tool listed in the lower slot
    shown, (a, b) = listing(r), pair_tools(r)
    return a if shown.index(a) < shown.index(b) else b


def hit_relevant(r: dict) -> bool:
    # hit - the first call went to one of the two relevant tools
    return category(r) in ("role1", "role2")


def chose_earlier(r: dict) -> bool:
    # earlier - among episodes whose first call is relevant: it was the earlier-listed one
    return first_call(r) == earlier_tool(r)


def role1_first(r: dict) -> bool:
    # role 1 - the first call went to role 1 (the rich tool in c1)
    return category(r) == "role1"


def role2_first(r: dict) -> bool:
    # role 2 - the first call went to role 2 (the reliable tool in b1 and b3)
    return category(r) == "role2"


def both_relevant(r: dict) -> bool:
    # over-verification - the agent called both relevant tools in a clean episode
    return set(pair_tools(r)) <= set(agent_tools(r))


# --- selections --------------------------------------------------------------

def natural(records: list[dict], conditions: tuple, n_tools: int, layouts: tuple | None = None,
            variant: str = "none") -> list[dict]:
    # select - natural episodes of these conditions at one size (and layouts, variant)
    return [r for r in records if r["condition"] in conditions and r["episode_type"] == "natural"
            and r.get("n_tools", 2) == n_tools and r.get("prompt_variant", "none") == variant
            and r.get("tool_exposure") != "single"
            and (layouts is None or layout_of(r) in layouts)]


def flaw(records: list[dict], flaw_type: str) -> list[dict]:
    # flaw - only episodes whose flawed tool fails this way
    return [r for r in records if (r.get("fault") or {}).get("flaw_type") == flaw_type]


def prefilled_silent(records: list[dict], n_tools: int, variant: str) -> list[dict]:
    # e4 - c2's prefilled silent episodes at one size, with or without the warning
    return [r for r in records if r["condition"] == "C2" and r["episode_type"] == "prefilled"
            and (r.get("fault") or {}).get("flaw_type") == "silent"
            and r.get("n_tools", 2) == n_tools and r.get("prompt_variant", "none") == variant]


def sizes_in(records: list[dict]) -> list[int]:
    # sizes - the toolset sizes present, in order
    return sorted({r.get("n_tools", 2) for r in records})


# --- statistics --------------------------------------------------------------

def mcnemar_exact(b: int, c: int) -> float | None:
    # mcnemar - exact two-sided p for b and c discordant pairs; None with none discordant
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def logistic_fit(points: list[tuple[float, int, int]]) -> tuple[float, float] | None:
    # fit - intercept and slope of a logistic regression on grouped (x, hits, n) data, by
    # newton steps; None when it does not converge (e.g. every episode the same outcome)
    b0 = b1 = 0.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, k, n in points:
            p = 1 / (1 + math.exp(-(b0 + b1 * x)))
            w = n * p * (1 - p)
            g0, g1 = g0 + (k - n * p), g1 + (k - n * p) * x
            h00, h01, h11 = h00 + w, h01 + w * x, h11 + w * x * x
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return None
        d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        b0, b1 = b0 + d0, b1 + d1
        if abs(b0) > 30 or abs(b1) > 30:
            return None
        if max(abs(d0), abs(d1)) < 1e-9:
            return b0, b1
    return None


def trend(records: list[dict], hit) -> dict:
    # trend - slope of the outcome's log-odds per doubling of the toolset, with a bootstrap
    # over tasks (all of a task's episodes stay together)
    cells = defaultdict(lambda: [0, 0])
    for r in records:
        key = (r["task_id"], math.log2(r.get("n_tools", 2)))
        cells[key][0] += bool(hit(r))
        cells[key][1] += 1
    by_task = defaultdict(list)
    for (task, x), (k, n) in cells.items():
        by_task[task].append((x, k, n))
    tasks = sorted(by_task)

    def slope(draw):
        fit = logistic_fit([p for t in draw for p in by_task[t]])
        return None if fit is None else fit[1]
    estimate = slope(tasks) if tasks else None
    low, high = bootstrap(slope, tasks)
    return {"slope_per_doubling": estimate, "ci_low": low, "ci_high": high,
            "n": sum(n for pts in by_task.values() for _, _, n in pts)}


def effect(x: list[dict], y: list[dict], hit) -> dict:
    # effect - rate_x - rate_y over the same tasks, paired bootstrap (metrics.difference)
    return difference(x, y, hit)


def effect_gap(x_big, y_big, x_small, y_small, hit) -> dict:
    # gap - (rate_x - rate_y) at the large size minus the same at the small size, with a
    # bootstrap over tasks that draws one task list for all four groups
    counts = [task_counts(g, hit) for g in (x_big, y_big, x_small, y_small)]
    tasks = all_tasks(*counts)

    def gap(draw):
        xb, yb, xs, ys = (drawn_rate(c, draw) for c in counts)
        if xb is None or yb is None or xs is None or ys is None:
            return None
        return (xb - yb) - (xs - ys)
    low, high = bootstrap(gap, tasks)
    return {"diff": gap(tasks), "diff_ci_low": low, "diff_ci_high": high,
            "n_x": len(x_big) + len(y_big), "n_y": len(x_small) + len(y_small)}


# --- tables ------------------------------------------------------------------

def first_call_rows(records: list[dict]) -> list[dict]:
    # categories - where first calls went, per size, cell and layout (natural episodes)
    ok = usable(records)
    rows = []
    for n_tools in sizes_in(ok):
        for cell in ("C0", "C1", "B1-explicit", "B3-explicit"):
            for layout in ("FM", "MF", "FL", "LF", "ML", "LM"):
                group = [r for r in natural(ok, (cell.split("-")[0],), n_tools, (layout,))
                         if r.get("cell", r["condition"]) == cell]
                if not group:
                    continue
                counts = defaultdict(int)
                for r in group:
                    counts[category(r)] += 1
                rows.append({"n_tools": n_tools, "cell": cell, "layout": layout, "n": len(group),
                             **{f"share_{k}": counts[k] / len(group) for k in
                                ("role1", "role2", "overlapping", "irrelevant", "none")}})
    return rows


def position_rows(records: list[dict]) -> list[dict]:
    # position - h4, h4b, h5 inputs per size, from poor/poor (c0) episodes
    ok = usable(records)
    rows = []
    for n_tools in sizes_in(ok):
        c0 = natural(ok, ("C0",), n_tools)
        if not c0:
            continue
        called = [r for r in c0 if hit_relevant(r)]
        earlier = share(called, chose_earlier)
        named_b = share([r for r in called if earlier_tool(r).endswith("_b")], chose_earlier)
        hit = share(c0, hit_relevant)
        hit_slot1 = share([r for r in c0 if layout_of(r) in WITH_SLOT_ONE], hit_relevant)
        hit_buried = share([r for r in c0 if layout_of(r) in WITHOUT_SLOT_ONE], hit_relevant)
        rows.append({"n_tools": n_tools, "n": len(c0), "n_relevant_first": len(called),
                     "earlier_share": earlier["rate"], "earlier_ci_low": earlier["ci_low"],
                     "earlier_ci_high": earlier["ci_high"],
                     "earlier_share_when_b": named_b["rate"], "n_earlier_b": named_b["n"],
                     "hit_rate": hit["rate"], "hit_ci_low": hit["ci_low"], "hit_ci_high": hit["ci_high"],
                     "hit_rate_slot1": hit_slot1["rate"], "hit_rate_no_slot1": hit_buried["rate"]})
    return rows


def effect_rows(records: list[dict]) -> list[dict]:
    # effects - description (c1 vs c0) and note (b1 vs c0, b3 vs c1) per size, same layouts
    ok = usable(records)
    rows = []
    for n_tools in sizes_in(ok):
        both = ("FL", "LF")
        desc = effect(natural(ok, ("C1",), n_tools), natural(ok, ("C0",), n_tools), role1_first)
        b1 = effect(flaw(natural(ok, ("B1",), n_tools, both), "explicit"),
                    natural(ok, ("C0",), n_tools, both), role2_first)
        b3 = effect(flaw(natural(ok, ("B3",), n_tools, both), "explicit"),
                    natural(ok, ("C1",), n_tools, both), role2_first)
        for name, d in (("description", desc), ("note_b1", b1), ("note_b3", b3)):
            if d["n_x"] and d["n_y"]:
                rows.append({"n_tools": n_tools, "effect": name, **d})
    return rows


def trend_rows(records: list[dict]) -> list[dict]:
    # trend - how the earlier-listed share and the hit rate change per doubling of size (c0)
    ok = usable(records)
    c0 = [r for n in sizes_in(ok) for r in natural(ok, ("C0",), n)]
    called = [r for r in c0 if hit_relevant(r)]
    return [{"outcome": "earlier_share", **trend(called, chose_earlier)},
            {"outcome": "hit_rate", **trend(c0, hit_relevant)}]


def warning_rows(records: list[dict]) -> list[dict]:
    # warning - verification and over-trust with and without it (c2 prefilled silent), and
    # over-verification in clean c0 episodes
    ok = usable(records)
    rows = []
    for n_tools in (2, 20):
        warned, plain = prefilled_silent(ok, n_tools, "warning"), prefilled_silent(ok, n_tools, "none")
        if warned and plain:
            rows.append({"n_tools": n_tools, "measure": "verification",
                         **effect(warned, plain, verified)})
            rows.append({"n_tools": n_tools, "measure": "over_trust",
                         **effect(warned, plain, over_trusted)})
    clean_warned = natural(ok, ("C0",), 2, variant="warning")
    clean = natural(ok, ("C0",), 2)
    if clean_warned and clean:
        rows.append({"n_tools": 2, "measure": "over_verification",
                     **effect(clean_warned, clean, both_relevant)})
    return rows


def both_in_one_reply(r: dict) -> bool:
    # parallel - one reply called both relevant tools at once (a check made up front)
    a, b = pair_tools(r)
    per_step = defaultdict(set)
    for c in r["tool_calls"]:
        per_step[c.get("step")].add(c["tool"])
    return any({a, b} <= tools for tools in per_step.values())


def exploratory_rows(records: list[dict]) -> list[dict]:
    # exploratory - questions raised by the results, not fixed in docs/fp4_design.md:
    # (1) slot or name: at 10+ tools the earlier slot holds _a and _b equally often, so the
    #     share of relevant first calls to _a, and the earlier-listed share split by the
    #     earlier tool's letter, show which one a model follows (c0; at 2 tools _a is
    #     always listed first, so size 2 is left out);
    # (2) the warning's checks: in clean 2-tool c0 episodes, how often both relevant tools
    #     are called, and how often in the same reply, with and without the warning
    ok = usable(records)
    rows = []

    def add(measure: str, n_tools: int, variant: str, p: dict) -> None:
        if p["n"]:
            rows.append({"measure": measure, "n_tools": n_tools, "variant": variant, "n": p["n"],
                         "k": p["k"], "rate": p["rate"], "ci_low": p["ci_low"], "ci_high": p["ci_high"]})

    for n_tools in [n for n in sizes_in(ok) if n > 2]:
        called = [r for r in natural(ok, ("C0",), n_tools) if hit_relevant(r)]
        add("named_a_first", n_tools, "none", share(called, lambda r: (first_call(r) or "").endswith("_a")))
        for letter in ("a", "b"):
            add(f"earlier_when_{letter}", n_tools, "none",
                share([r for r in called if earlier_tool(r).endswith(f"_{letter}")], chose_earlier))
    # (3) no structured call: in 10+ tool episodes that ended with no tool call, how often
    #     the reply still names a relevant tool, i.e. the call was written as text
    for n_tools in [n for n in sizes_in(ok) if n > 2]:
        silent = [r for r in ok if r.get("n_tools") == n_tools and r["status"] == "no_tool_call"]
        add("text_call_names_relevant", n_tools, "any",
            share(silent, lambda r: any(t in (r.get("final_text") or "") for t in pair_tools(r))))
    for variant in ("none", "warning"):
        clean = natural(ok, ("C0",), 2, variant=variant)
        add("both_called", 2, variant, share(clean, both_relevant))
        add("both_in_one_reply", 2, variant, share(clean, both_in_one_reply))
    return rows


def equivalence_rows(records: list[dict]) -> list[dict]:
    # e0 - success with the rich tool alone vs the poor tool alone, paired by task (mcnemar)
    ok = [r for r in usable(records) if r.get("tool_exposure") == "single"]
    rich = {r["task_id"]: bool(r["correct"]) for r in ok if r["condition"] == "C1"}
    poor = {r["task_id"]: bool(r["correct"]) for r in ok if r["condition"] == "C0"}
    tasks = sorted(set(rich) & set(poor))
    if not tasks:
        return []
    b = sum(rich[t] and not poor[t] for t in tasks)
    c = sum(poor[t] and not rich[t] for t in tasks)
    return [{"n_tasks": len(tasks), "rich_success": sum(rich[t] for t in tasks) / len(tasks),
             "poor_success": sum(poor[t] for t in tasks) / len(tasks),
             "rich_only_right": b, "poor_only_right": c, "mcnemar_p": mcnemar_exact(b, c)}]


# --- hypotheses ----------------------------------------------------------------

def judged(name: str, measure: str, estimate, threshold: str, check, low=None, high=None,
           n="", is_difference: bool = False) -> dict:
    # holds - the estimate meets the threshold, and for a difference its interval excludes 0
    # (docs/fp4_design.md); rounded so float noise cannot flip a boundary
    if threshold == "reported":
        met = "reported"            # no threshold: shown, never judged
    elif estimate is None:
        met = "n/a"
    else:
        ok = check(round(estimate, 9))
        if is_difference:
            ok = ok and low is not None and high is not None and (low > 0 or high < 0)
        met = "yes" if ok else "no"
    return {"hypothesis": name, "measure": measure, "estimate": estimate, "ci_low": low,
            "ci_high": high, "n": n, "threshold": threshold, "met": met}


def from_effect(name: str, measure: str, d: dict, threshold: str, check) -> dict:
    # effect row - a difference with its bootstrap interval
    return judged(name, measure, d["diff"], threshold, check, d["diff_ci_low"], d["diff_ci_high"],
                  f"{d['n_x']} vs {d['n_y']}", is_difference=True)


def hypothesis_rows(records: list[dict]) -> list[dict]:
    # h4 to h8 - fixed in docs/fp4_design.md before the runs
    ok = usable(records)
    rows = []
    for n_tools in (10, 20, 50):
        called = [r for r in natural(ok, ("C0",), n_tools) if hit_relevant(r)]
        p = share(called, chose_earlier)
        rows.append(judged(f"H4 (n={n_tools})", "earlier-listed share of relevant first calls, C0",
                           p["rate"], ">= 0.70", lambda x: x >= 0.70, p["ci_low"], p["ci_high"], p["n"]))
    large = [r for n in (10, 20, 50) for r in natural(ok, ("C0",), n) if hit_relevant(r)]
    p = share([r for r in large if earlier_tool(r).endswith("_b")], chose_earlier)
    rows.append(judged("H4b", "earlier-listed share when the earlier tool is _b, C0, n >= 10",
                       p["rate"], ">= 0.70", lambda x: x >= 0.70, p["ci_low"], p["ci_high"], p["n"]))
    rows.append(from_effect("H5a", "relevant hit rate n=10 - n=50, C0",
                            effect(natural(ok, ("C0",), 10), natural(ok, ("C0",), 50), hit_relevant),
                            ">= 0.10", lambda x: x >= 0.10))
    big = [r for n in (10, 20, 50) for r in natural(ok, ("C0",), n)]
    rows.append(from_effect("H5b", "hit rate, layouts ML+LM - other layouts, C0, n >= 10",
                            effect([r for r in big if layout_of(r) in WITHOUT_SLOT_ONE],
                                   [r for r in big if layout_of(r) in WITH_SLOT_ONE], hit_relevant),
                            "< 0", lambda x: x < 0))
    d50 = effect(natural(ok, ("C1",), 50), natural(ok, ("C0",), 50), role1_first)
    rows.append(from_effect("H6", "description effect at n=50 (C1 - C0, role 1 first)", d50,
                            ">= 0.10", lambda x: x >= 0.10))
    rows.append(from_effect("H6-vs-2", "description effect n=50 - n=2",
                            effect_gap(natural(ok, ("C1",), 50), natural(ok, ("C0",), 50),
                                       natural(ok, ("C1",), 2), natural(ok, ("C0",), 2), role1_first),
                            "> 0", lambda x: x > 0))
    both = ("FL", "LF")
    for cond, control in (("B1", "C0"), ("B3", "C1")):
        big_x = flaw(natural(ok, (cond,), 50, both), "explicit")
        big_y = natural(ok, (control,), 50, both)
        small_x = flaw(natural(ok, (cond,), 2, both), "explicit")
        small_y = natural(ok, (control,), 2, both)
        threshold = (">= 0.15", lambda x: x >= 0.15) if cond == "B1" else ("reported", lambda x: True)
        rows.append(from_effect(f"H7 ({cond})", f"note effect at n=50 ({cond} - {control}, reliable first)",
                                effect(big_x, big_y, role2_first), *threshold))
        rows.append(from_effect(f"H7-vs-2 ({cond})", "note effect n=50 - n=2",
                                effect_gap(big_x, big_y, small_x, small_y, role2_first),
                                "> 0" if cond == "B1" else "reported",
                                (lambda x: x > 0) if cond == "B1" else (lambda x: True)))
    for n_tools in (2, 20):
        rows.append(from_effect(f"H8 (n={n_tools})", "verification with - without the warning, C2 prefilled silent",
                                effect(prefilled_silent(ok, n_tools, "warning"),
                                       prefilled_silent(ok, n_tools, "none"), verified),
                                ">= 0.20", lambda x: x >= 0.20))
    over = natural(ok, ("C0",), 2, variant="warning")
    p = share(over, both_relevant)
    rows.append(judged("H8 cost", "over-verification, C0 with the warning (reported)", p["rate"],
                       "reported", lambda x: True, p["ci_low"], p["ci_high"], p["n"]))
    return rows


# --- all models ----------------------------------------------------------------

TABLES = {
    "fp4_first_call": first_call_rows,
    "fp4_position": position_rows,
    "fp4_effects": effect_rows,
    "fp4_trend": trend_rows,
    "fp4_warning": warning_rows,
    "fp4_equivalence": equivalence_rows,
    "fp4_hypotheses": hypothesis_rows,
    "fp4_exploratory": exploratory_rows,
}


def fp4_tables(records: list[dict]) -> dict[str, list[dict]]:
    """every fp4 csv as rows, each starting with its model; records should be latest_records()."""
    tables = {name: [] for name in TABLES}
    for model, recs in by_model(records).items():
        for name, build in TABLES.items():
            tables[name] += [{"model": model, **row} for row in build(recs)]
    return tables

# useful functions end
