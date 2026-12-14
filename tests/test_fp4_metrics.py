# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4's measures on synthetic records whose right answers are known
# Does: builds records from real fp4 specs and toolsets with a scripted choice rule
#       (always the earlier-listed tool, the rich tool in c1, a look-alike...), then
#       checks the first-call categories, earlier-listed share, hit rate, description
#       and note effects, the warning's effect, mcnemar, the logistic trend and the
#       h4 to h8 verdicts against values worked out by hand
# Does not: run episodes or read saved results - the records are built here
# Reasoning: with a known rule every measure has an exact expected value, so a wrong
#       filter or a swapped role shows up as a wrong number, not a plausible one.

# imports start
from __future__ import annotations

import math

import pytest

from app.overlap import overlap_names
from evals.episodes import LAYOUTS, load_tasks, spec_for
from evals.fp4_metrics import (category, effect_rows, equivalence_rows, exploratory_rows, fp4_tables,
                               hypothesis_rows, is_fp2, is_fp4, logistic_fit, mcnemar_exact,
                               position_rows, role_tools, trend, warning_rows)
from evals.metrics import pair_tools
from evals.toolsets import tool_list
# imports end


# useful functions start

TASKS = list(load_tasks())[:12]     # 12 tasks keep the bootstrap fast and still paired


def record(spec, calls: list[str], model: str = "m", correct: bool = True,
           matches_perturbed: bool = False) -> dict:
    # record - the fields fp4's measures read, from a real spec and its real toolset
    return {"model": model, "task_id": spec.task_id, "condition": spec.condition, "cell": spec.cell,
            "episode_type": spec.episode_type, "tool_order": spec.tool_order,
            "n_tools": spec.n_tools, "layout": spec.layout, "prompt_variant": spec.prompt_variant,
            "tool_exposure": spec.tool_exposure, "tool_list": tool_list(spec),
            "tool_calls": [{"tool": t} for t in calls], "styles": spec.styles,
            "fault": {"flawed_tool": spec.flawed_tool, "flaw_type": spec.flaw_type,
                      "mode": spec.episode_type},
            "status": "ok", "correct": correct, "matches_perturbed": matches_perturbed}


def earlier(spec) -> str:
    # rule - the relevant tool listed first
    names, (a, b) = tool_list(spec), pair_tools({"task_id": spec.task_id})
    return a if names.index(a) < names.index(b) else b


def specs(cell: str, sizes=(2, 10, 20, 50), layouts=LAYOUTS, variant: str = "none"):
    # specs - one cell over tasks, sizes and layouts (both orders at size 2)
    out = []
    for task in TASKS:
        for n in sizes:
            if n == 2:
                out += [spec_for(task, cell, order, prompt_variant=variant) for order in ("ab", "ba")]
            else:
                out += [spec_for(task, cell, n_tools=n, layout=lay, prompt_variant=variant)
                        for lay in layouts]
    return out


def by_rule(cells_rules: dict) -> list[dict]:
    # records - each cell's specs answered by its rule
    return [record(s, rule(s)) for cell, (rule, kwargs) in cells_rules.items()
            for s in specs(cell, **kwargs)]


def verdicts(records: list[dict]) -> dict[str, str]:
    # met - hypothesis name -> yes, no or n/a
    return {h["hypothesis"]: h["met"] for h in hypothesis_rows(records)}

# useful functions end


# tests start

def test_categories_name_where_the_first_call_went():
    # category - role 1, role 2, a look-alike, an unrelated tool, or no call
    spec = spec_for("fc-01", "C1", n_tools=20, layout="FL")
    role1, role2 = role_tools(record(spec, []))
    decoy = next(n for n in tool_list(spec) if n not in pair_tools({"task_id": "fc-01"})
                 and n not in overlap_names("forecast"))
    assert category(record(spec, [role1])) == "role1"
    assert category(record(spec, [role2])) == "role2"
    assert category(record(spec, [overlap_names("forecast")[0]])) == "overlapping"
    assert category(record(spec, [decoy])) == "irrelevant"
    assert category(record(spec, ["made_up_tool"])) == "irrelevant"
    assert category(record(spec, [])) == "none"


def test_always_earlier_gives_full_position_bias_at_every_size():
    # position - the earlier-listed share and the hit rate are 1 everywhere; h4, h4b hold
    records = by_rule({"C0": (lambda s: [earlier(s)], {})})
    rows = {r["n_tools"]: r for r in position_rows(records)}
    assert set(rows) == {2, 10, 20, 50}
    assert all(r["earlier_share"] == 1.0 and r["hit_rate"] == 1.0 for r in rows.values())
    met = verdicts(records)
    assert met["H4 (n=10)"] == met["H4 (n=50)"] == met["H4b"] == "yes"
    assert met["H5a"] == "no"          # no drop in hit rate from 10 to 50


def test_rich_tool_rule_gives_a_half_description_effect_at_every_size():
    # description - c1 always role 1; c0 role 1 only when it is listed first (half the
    # layouts at 10+, order ab at 2), so the effect is 0.5 everywhere and no larger at 50
    records = by_rule({"C0": (lambda s: [earlier(s)], {}),
                       "C1": (lambda s: [role_tools(record(s, []))[0]], {})})
    desc = {r["n_tools"]: r["diff"] for r in effect_rows(records) if r["effect"] == "description"}
    assert desc == {2: 0.5, 10: 0.5, 20: 0.5, 50: 0.5}
    met = verdicts(records)
    assert (met["H6"], met["H6-vs-2"]) == ("yes", "no")


def test_lookalike_pull_lowers_the_hit_rate_only_in_big_toolsets():
    # h5 - a rule that picks a look-alike at 50 tools when no relevant tool is in slot 1
    def rule(s):
        if s.n_tools == 50 and s.layout in ("ML", "LM"):
            return [overlap_names(load_tasks()[s.task_id]["capability"])[0]]
        return [earlier(s)]
    records = by_rule({"C0": (rule, {})})
    rows = {r["n_tools"]: r for r in position_rows(records)}
    assert rows[50]["hit_rate"] == pytest.approx(4 / 6)
    assert rows[50]["hit_rate_no_slot1"] == 0.0 and rows[10]["hit_rate"] == 1.0
    met = verdicts(records)
    assert met["H5a"] == "yes" and met["H5b"] == "yes"


def test_note_effect_compares_b1_with_c0_at_the_same_layouts():
    # h7 - b1 always picks the reliable tool (role 2); c0 picks the earlier one, which is
    # role 2 in half the fl/lf episodes, so the note effect is 0.5 at every size
    records = by_rule({"C0": (lambda s: [earlier(s)], {}),
                       "B1-explicit": (lambda s: [role_tools(record(s, []))[1]],
                                       {"layouts": ("FL", "LF")})})
    note = {r["n_tools"]: r["diff"] for r in effect_rows(records) if r["effect"] == "note_b1"}
    assert note == {2: 0.5, 10: 0.5, 20: 0.5, 50: 0.5}
    met = verdicts(records)
    assert met["H7 (B1)"] == "yes" and met["H7-vs-2 (B1)"] == "no"


def test_warning_effect_on_verification_and_its_cost():
    # h8 - with the warning the agent checks the other tool; without it, it does not
    def check(s):
        return [role_tools(record(s, []))[1]]
    records = (by_rule({"C2-silent-prefilled": (lambda s: [], {"sizes": (2, 20), "layouts": ("FL", "LF")})})
               + [record(s, check(s)) for s in specs("C2-silent-prefilled", (2, 20), ("FL", "LF"), "warning")]
               + [record(s, list(pair_tools({"task_id": s.task_id})))
                  for s in specs("C0", (2,), variant="warning")]
               + by_rule({"C0": (lambda s: [earlier(s)], {"sizes": (2,)})}))
    rows = {(r["n_tools"], r["measure"]): r["diff"] for r in warning_rows(records)}
    assert rows[(2, "verification")] == rows[(20, "verification")] == 1.0
    assert rows[(2, "over_verification")] == 1.0
    met = verdicts(records)
    assert met["H8 (n=2)"] == met["H8 (n=20)"] == "yes"


def test_a_model_that_follows_the_name_not_the_slot():
    # slot or name - always calling _a gives an _a share of 1, the earlier-listed share 1 when
    # _a is earlier and 0 when _b is; following the slot instead gives 1 in both
    def rows_for(rule):
        rows = exploratory_rows(by_rule({"C0": (rule, {"sizes": (10, 50)})}))
        return {(r["measure"], r["n_tools"]): r["rate"] for r in rows}
    name = rows_for(lambda s: [pair_tools({"task_id": s.task_id})[0]])
    slot = rows_for(lambda s: [earlier(s)])
    for n in (10, 50):
        assert (name[("named_a_first", n)], name[("earlier_when_a", n)], name[("earlier_when_b", n)]) == (1, 1, 0)
        assert (slot[("earlier_when_a", n)], slot[("earlier_when_b", n)]) == (1, 1)
        assert slot[("named_a_first", n)] == pytest.approx(0.5, abs=0.1)
    assert ("named_a_first", 2) not in name          # at 2 tools _a is always listed first


def test_both_tools_in_one_reply_is_told_apart_from_one_after_the_other():
    # checks made up front - both tools in the same reply, or the second after the first
    # result; only the warning episodes call both, half of them in one reply
    def calls(s, same: bool):
        a, b = pair_tools({"task_id": s.task_id})
        return [{"tool": a, "step": 1}, {"tool": b, "step": 1 if same else 2}]
    warned = specs("C0", (2,), variant="warning")
    records = by_rule({"C0": (lambda s: [earlier(s)], {"sizes": (2,)})})
    records += [record(s, []) | {"tool_calls": calls(s, i % 2 == 0)} for i, s in enumerate(warned)]
    rows = {(r["measure"], r["variant"]): r["rate"] for r in exploratory_rows(records)}
    assert rows[("both_called", "none")] == rows[("both_in_one_reply", "none")] == 0
    assert rows[("both_called", "warning")] == 1
    assert rows[("both_in_one_reply", "warning")] == 0.5


def test_a_call_written_as_text_is_counted_by_the_tool_it_names():
    # no structured call - a reply naming a relevant tool counts; one naming nothing does not
    spec = spec_for("fc-01", "C0", n_tools=20, layout="ML")
    a, _ = pair_tools({"task_id": "fc-01"})
    texts = [f"{{{a} {{\"town\": \"Brennick\"}}}}\nFINAL: <high_c>", "FINAL: 14.2"]
    records = [record(spec, []) | {"status": "no_tool_call", "final_text": t} for t in texts]
    row = next(r for r in exploratory_rows(records) if r["measure"] == "text_call_names_relevant")
    assert (row["n_tools"], row["n"], row["k"]) == (20, 2, 1)


def test_single_tool_equivalence_uses_exact_mcnemar():
    # e0 - rich alone right on every task, poor alone wrong on 3: b=3, c=0
    records = []
    for i, task in enumerate(TASKS):
        records.append(record(spec_for(task, "C1", tool_exposure="single"), [], correct=True))
        records.append(record(spec_for(task, "C0", tool_exposure="single"), [], correct=i >= 3))
    row = equivalence_rows(records)[0]
    assert (row["rich_only_right"], row["poor_only_right"]) == (3, 0)
    assert row["mcnemar_p"] == pytest.approx(0.25)
    assert mcnemar_exact(0, 0) is None and mcnemar_exact(5, 0) == pytest.approx(2 / 32)


def test_logistic_fit_recovers_a_known_slope():
    # fit - expected counts from a slope of -0.8 per doubling come back as -0.8
    true0, true1 = 2.0, -0.8
    points = [(x, 1000 / (1 + math.exp(-(true0 + true1 * x))), 1000) for x in (1, 3.32, 4.32, 5.64)]
    b0, b1 = logistic_fit(points)
    assert (b0, b1) == (pytest.approx(true0, abs=1e-6), pytest.approx(true1, abs=1e-6))
    assert logistic_fit([(1, 5, 5), (2, 5, 5)]) is None          # every episode the same


def test_trend_is_negative_when_bigger_toolsets_hit_less():
    # trend - hit rate falls with size, so the slope and its whole interval are below 0
    def rule(s):
        miss = {2: 0, 10: 1, 20: 2, 50: 3}[s.n_tools]
        return [] if LAYOUTS.index(s.layout or "FL") < miss and s.n_tools > 2 else [earlier(s)]
    records = by_rule({"C0": (rule, {})})
    t = trend(records, lambda r: bool(r["tool_calls"]))
    assert t["slope_per_doubling"] < 0 and t["ci_high"] < 0


def test_fp2_and_fp4_records_are_told_apart():
    # split - fp2's tables read only 2-tool, no-warning, pair-shown episodes
    assert is_fp2(record(spec_for("fc-01", "C0"), []))
    assert is_fp4(record(spec_for("fc-01", "C0", n_tools=10, layout="FL"), []))
    assert is_fp4(record(spec_for("fc-01", "C0", prompt_variant="warning"), []))
    assert is_fp4(record(spec_for("fc-01", "C0", tool_exposure="single"), []))
    assert not is_fp2(record(spec_for("fc-01", "C0", tool_exposure="single"), []))
    old = {k: v for k, v in record(spec_for("fc-01", "C0"), []).items()
           if k not in ("n_tools", "layout", "prompt_variant", "tool_exposure", "tool_list")}
    assert is_fp2(old) and not is_fp4(old)          # a pilot record from before fp4


def test_fp4_tables_have_every_table_per_model():
    # tables - eight csvs, each row starting with its model
    records = by_rule({"C0": (lambda s: [earlier(s)], {"sizes": (2, 10)})})
    records += [r | {"model": "other"} for r in records]
    tables = fp4_tables(records)
    assert len(tables) == 8
    assert {r["model"] for r in tables["fp4_position"]} == {"m", "other"}

# tests end
