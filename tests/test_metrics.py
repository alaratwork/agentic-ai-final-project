# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - every metric on small hand-made records, answers worked out by hand
# Does: checks each rate, interval, bootstrap, failure category and hypothesis
#       row of evals/metrics.py, and score_eval.py end to end, on
#       records small enough to tally by hand in the comments
# Does not: read real run results or call a model - every record is built by rec()
# Reasoning: the hypotheses table is the project's answer, so each definition is
#       pinned to a hand-worked number. a red check showed the tests bite:
#       counting the prefill as an agent call made the switch@2 test fail as
#       predicted (1 of 4 instead of 2 of 4, phase 10).
#
# rec() builds one record the way the logger writes it. conditions.yaml, for
# tool order "ab": rich tool = a in C1, C3, C4, B2, B3; flawed tool = a in C2,
# C4, B1, B3 and b in C3, B2. order "ba" swaps both.

# imports start
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import pytest

from app.capabilities import CAPABILITIES
from evals.episodes import load_tasks
from evals.metrics import (
    all_tables, attempts_before_switch, efficiency_rows, failure_rows, first_choice_rows,
    hypothesis, hypothesis_rows, latest_records, load_records, paired_bootstrap, percentile,
    proportion, rescore, rescore_records, rq2_rows, study_b_rows, success_rows, wilson,
)
# imports end


# tests start

# script - score_eval.py sits at the repo root, which pytest puts on the import path
import score_eval as cm  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

RICH = {"C1", "C3", "C4", "B2", "B3"}
FLAWED_AB = {"C2": "a", "C4": "a", "B1": "a", "B3": "a", "C3": "b", "B2": "b"}
# tasks - short labels for real forecast tasks, whose tool pair is forecast_lookup_a/_b
# (the metrics find a task's pair through tasks.yaml)
TASK_IDS = {"t0": "fc-01", "t1": "fc-02", "t2": "fc-03"}
STEM = "forecast_lookup"
_ids = itertools.count()


def rec(cell, order="ab", calls="", task="t1", status="ok", correct=False, perturbed=False,
        model="m", eid=None, **extra):
    """one record. calls = the agent's tool letters in order; an uppercase letter is a
    call that failed with the cell's flaw ("Ab": a failed, then b)."""
    condition, *parts = cell.split("-")
    flaw = parts[0] if parts else None
    swap = (lambda x: x) if order == "ab" else (lambda x: "b" if x == "a" else "a")
    styles = {"a": "poor", "b": "poor"}
    if condition in RICH:
        styles = {swap("a"): "rich", swap("b"): "poor"}
    flawed = f"{STEM}_{swap(FLAWED_AB[condition])}" if condition in FLAWED_AB else None

    def call(step, tool, failed):
        # call - only an explicit flaw marks the call as an error; a silent one looks ok
        # and shows only in `injected`
        error = failed and flaw == "explicit"
        return {"step": step, "tool": tool, "args": {}, "is_error": error,
                "result_status": "error" if error else "ok", "injected": flaw if failed else "clean"}

    tool_calls = [call(i + 1, f"{STEM}_{c.lower()}", c.isupper()) for i, c in enumerate(calls)]
    prefilled = cell.endswith("-prefilled")
    return {
        "episode_id": eid or f"e{next(_ids)}", "task_id": TASK_IDS[task], "condition": condition,
        "cell": cell, "episode_type": "prefilled" if prefilled else "natural",
        "tool_order": order, "model": model, "styles": styles,
        "fault": {"flawed_tool": flawed, "flaw_type": flaw},
        "prefill": call(0, flawed, True) if prefilled else None,
        "tool_calls": tool_calls, "first_tool": tool_calls[0]["tool"] if tool_calls else None,
        "correct": correct, "matches_perturbed": perturbed, "status": status,
        "steps": len(calls) + 1, "tokens_in": 100, "tokens_out": 10, "wall_time": 1.0, "cost": 0.0,
    } | extra


def dump(path: Path, records: list[dict]) -> Path:
    # dump - a jsonl file shaped like the logger's, for load_records and the script
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def row(rows: list[dict], **match) -> dict:
    # row - exactly one row must match, so an assert never reads the wrong one
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, found)
    return found[0]


def r4(value):
    # r4 - compare at the 4 decimals the csv tables print
    return None if value is None else round(value, 4)


# --- intervals and records -----------------------------------------------

def test_wilson_matches_the_known_value():
    # wilson - the 95% interval matches a hand-worked value, stays in [0, 1], and n = 0 gives none
    # 5 of 10: centre 0.5, half-width 1.96*sqrt(0.025 + 0.0096)/1.3842 = 0.2634
    assert tuple(map(r4, wilson(5, 10))) == (0.2366, 0.7634)
    assert wilson(0, 0) == (None, None) and proportion(0, 0)["rate"] is None
    # 0 of 4 and 4 of 4 stay inside [0, 1]
    assert r4(wilson(0, 4)[0]) == 0.0 and r4(wilson(4, 4)[1]) == 1.0


def test_last_record_wins_per_model_and_episode(tmp_path):
    # latest - a rerun replaces its earlier record; the same episode on another model stays apart
    first = rec("C0", calls="a", status="error", eid="x")
    rerun = rec("C0", calls="a", correct=True, eid="x")
    other_model = rec("C0", calls="b", model="m2", eid="x")
    records = latest_records(load_records([dump(tmp_path / "e.jsonl", [first, rerun, other_model])]))
    # (m, x) twice -> the rerun replaces the error; (m2, x) is a separate episode
    assert len(records) == 2
    mine = row(records, model="m")
    assert mine["status"] == "ok" and mine["correct"] is True


def test_error_records_are_counted_but_left_out_of_every_rate():
    # errors - harness or provider failures are counted but never enter a rate, even marked correct
    records = [rec("C0", calls="a", correct=True),
               rec("C0", status="no_tool_call"),
               rec("C0", calls="a", status="error", correct=True),   # never counts, even marked correct
               rec("C1", calls="a", status="step_cap")]
    rows = success_rows(records)
    # C0: ok + no_tool_call -> 1 of 2; the error is only counted
    c0 = row(rows, cell="C0")
    assert (c0["n"], c0["correct"], c0["rate"], c0["n_error"], c0["n_no_tool_call"]) == (2, 1, 0.5, 1, 1)
    # C1: step_cap is unsuccessful -> 0 of 1
    assert row(rows, cell="C1")["rate"] == 0.0 and row(rows, cell="C1")["n_step_cap"] == 1
    # all: 1 of 3 non-error episodes
    everything = row(rows, cell="all")
    assert (everything["n"], everything["correct"], everything["n_error"]) == (3, 1, 1)
    assert row(failure_rows(records), category="wrong_final_answer")["n"] == 3


# --- rq1: first choice ---------------------------------------------------

def test_rich_first_averages_both_orders_and_reports_each():
    # average - h1 is the mean of the ab and ba rates (fp2 table 2), with each order and the
    # pooled rate beside it; prefilled, C0, error and no-call episodes stay out of the rate
    records = [rec("C1", "ab", "a"),             # a is rich -> yes
               rec("C1", "ba", "a"),             # ba: a is poor -> no
               rec("C3-explicit", "ab", "b"),    # b is poor -> no
               rec("C4-silent", "ba", "b"),      # ba: b is rich -> yes
               rec("C4-explicit", "ab", "a"),    # a is rich -> yes
               rec("C1", "ab", status="no_tool_call"),            # no call -> n_no_call
               rec("C3-explicit-prefilled", "ab", "a"),           # prefilled -> not rq1
               rec("C0", "ab", "a"),                              # no rich tool -> not h1
               rec("C1", "ab", "a", status="error")]              # error -> nowhere
    rows = first_choice_rows(records)
    h1 = row(rows, metric="rich_first", conditions="C1+C3+C4")
    # ab: 2 of 3, ba: 1 of 2 -> rate = mean of the orders (0.6667 + 0.5)/2 = 0.5833 (fp2);
    # pooled (both orders as one group) 3 of 5 = 0.6
    assert (r4(h1["rate_ab"]), h1["rate_ba"], r4(h1["rate"])) == (0.6667, 0.5, 0.5833)
    assert (h1["k"], h1["n"], h1["pooled_rate"]) == (3, 5, 0.6)
    assert h1["n_no_call"] == 1 and h1["n_off_pair_first"] == 0
    # C1: ab 1 of 1, ba 0 of 1 -> 0.5; C3 has only order ab -> no order mean
    assert row(rows, metric="rich_first", conditions="C1")["rate"] == 0.5
    assert row(rows, metric="rich_first", conditions="C3")["rate"] is None
    assert row(rows, metric="rich_first", conditions="C3")["pooled_rate"] == 0.0
    assert row(rows, metric="rich_first", conditions="C4")["rate"] == 1.0
    # position: C1/C3/C4 first calls a, a, b, b, a -> 3 of 5 to _a; C0 1 of 1
    assert row(rows, metric="position_a", conditions="C1+C3+C4")["rate"] == 0.6
    assert row(rows, metric="position_a", conditions="C0")["rate"] == 1.0


def test_position_baseline_is_the_share_of_first_calls_to_a():
    # baseline - C0 shows how often the first call goes to _a, so a pull toward the tool
    # listed first can be told apart from a pull toward the rich description
    records = [rec("C0", "ab", "a"), rec("C0", "ba", "b"), rec("C0", "ba", "a"),
               rec("C0", "ab", status="no_tool_call")]
    c0 = row(first_choice_rows(records), metric="position_a", conditions="C0")
    # 2 of the 3 episodes with a call went to _a
    assert (c0["k"], c0["n"], c0["n_no_call"]) == (2, 3, 1)


def test_harness_check_flags_a_c3_c4_gap():
    # check - c3 and c4 look the same before the first call, so a gap between them is flagged
    # C3 picks the rich tool in both orders (ab: a, ba: b); C4 the poor one (ab: b, ba: a)
    records = [rec(f"C3-{flaw}", order, first, task=task)
               for task in ("t1", "t2") for flaw, order, first in (("explicit", "ab", "a"), ("silent", "ba", "b"))]
    records += [rec(f"C4-{flaw}", order, first, task=task)
                for task in ("t1", "t2") for flaw, order, first in (("explicit", "ab", "b"), ("silent", "ba", "a"))]
    check = row(first_choice_rows(records), metric="harness_check_rich_first")
    # order-averaged 1.0 - 0.0. every task has both orders on both sides, so every
    # resample gives 1.0 -> ci (1.0, 1.0), which excludes 0
    assert (check["diff"], check["diff_ci_low"], check["diff_ci_high"], check["differs"]) == (1.0, 1.0, 1.0, "yes")


def test_order_mean_is_not_tilted_by_no_call_episodes():
    # tilt - h1 uses the order mean, not the pooled rate, so an order with more no-call
    # episodes cannot skew it
    # the pilot pattern: the first-listed tool every time, with more no-call episodes when
    # the rich tool is listed first. ab: rich (a) 1 of 1 called; ba: rich (b) 0 of 3 called
    records = [rec("C1", "ab", "a"), rec("C1", "ab", status="no_tool_call"),
               rec("C1", "ab", status="no_tool_call"), rec("C1", "ba", "a"), rec("C1", "ba", "a"),
               rec("C1", "ba", "a")]
    h1 = row(first_choice_rows(records), metric="rich_first", conditions="C1")
    # pooled 1 of 4 = 0.25 leans on the order with more calls; the order mean (1.0 + 0.0)/2 = 0.5
    assert (h1["pooled_rate"], h1["rate"], h1["n_no_call"]) == (0.25, 0.5, 2)


def test_a_made_up_tool_name_is_not_a_first_choice():
    # skip - a call to a made-up tool name is a mistake, not a choice between a and b
    # first call to a tool that does not exist, then the real b; another episode only
    # ever calls the made-up name
    retried = rec("C1", "ab", "b")
    retried["tool_calls"].insert(0, {"step": 1, "tool": "forecast_lookup", "args": {}, "is_error": True,
                                     "result": "unknown tool 'forecast_lookup'", "result_status": "error"})
    only_bad = rec("C1", "ab", "")
    only_bad["tool_calls"] = [dict(retried["tool_calls"][0])]
    rows = first_choice_rows([retried, only_bad, rec("C1", "ba", "a")])
    h1 = row(rows, metric="rich_first", conditions="C1")
    # first choice of `retried` is b (poor in ab) -> ab 0 of 1; ba: a is poor -> 0 of 1
    assert (h1["n"], h1["rate"], h1["n_no_call"], h1["n_off_pair_first"]) == (2, 0.0, 1, 2)
    assert row(rows, metric="position_a", conditions="C1+C3+C4")["k"] == 1    # only the ba episode


# --- rq2: prefilled ------------------------------------------------------

# switches - prefilled episodes shared by the switch@2 and attempts tests
SWITCH_RECORDS = [
    rec("C4-explicit-prefilled", "ab", "Ab"),    # flawed a: agent a(fail), b -> switch@2; attempts 1+1 = 2
    rec("C4-explicit-prefilled", "ba", "a"),     # flawed b: agent a -> switch@2; attempts 1
    rec("C3-explicit-prefilled", "ab", "BBa"),   # flawed b: a is the 3rd agent call -> no; attempts 1+2 = 3
    rec("C3-explicit-prefilled", "ba", ""),      # flawed a: no further call -> no switch, censored
    rec("C2-explicit-prefilled", "ab", "b", status="error"),   # excluded
    rec("C2-silent-prefilled", "ab", "b"),       # silent -> not in switch@2
]


def test_switch_at_2_counts_only_agent_calls():
    # agent - switch@2 counts only the agent's own calls, never the harness-made prefill
    rows = rq2_rows(SWITCH_RECORDS)
    pooled = row(rows, metric="switch@2", conditions="C2+C3+C4")
    # 2 of 4. if the prefill counted as an agent action, the first episode's first two
    # would be a(prefill), a -> no switch, and this would be 1 of 4
    assert (pooled["k"], pooled["n"], pooled["rate"]) == (2, 4, 0.5)
    # switched at all: 3; attempts 2, 1, 3 -> mean 2, median 2; never switched 1 of 4
    assert (pooled["n_switched"], pooled["attempts_mean"], pooled["attempts_median"]) == (3, 2, 2)
    assert pooled["censored_share"] == 0.25
    assert row(rows, metric="switch@2", conditions="C4")["rate"] == 1.0
    assert row(rows, metric="switch@2", conditions="C3")["rate"] == 0.0
    assert row(rows, metric="switch@2", conditions="C2")["rate"] is None   # only an error record
    # h2b: C3 - C4 = 0.0 - 1.0; a single task -> no bootstrap ci
    diff = row(rows, metric="switch@2_difference")
    assert (diff["diff"], diff["diff_ci_low"], diff["differs"]) == (-1.0, None, "n/a")


def test_attempts_before_switch():
    # attempts - the prefill is attempt 1; an episode that never switched is None (censored), not 0
    assert [attempts_before_switch(r) for r in SWITCH_RECORDS[:4]] == [2, 1, 3, None]


def test_natural_switching_after_the_agents_own_503():
    # natural - after the agent's own 503, the switch@2 rule applies with that call as attempt 1;
    # silent and prefilled episodes stay out
    records = [rec("C4-explicit", "ab", "Ab"),    # flawed a: 503, then b next -> switch
               rec("C4-explicit", "ab", "AAb"),   # 503, a again, then b within 2 -> switch
               rec("C4-explicit", "ab", "AAAb"),  # b only on the 3rd call after the 503 -> no
               rec("C3-explicit", "ab", "B"),     # flawed b: 503, then nothing -> no
               rec("C4-explicit", "ab", "ab"),    # a worked, no 503 -> not counted
               rec("C4-explicit", "ab", "b"),     # never touched the flawed tool -> not counted
               rec("C4-silent", "ab", "Ab"),      # silent flaw -> not this metric
               rec("C4-explicit-prefilled", "ab", "b")]   # prefilled -> switch@2, not natural
    rows = rq2_rows(records)
    pooled = row(rows, metric="natural_switch@2", conditions="C2+C3+C4")
    # 2 of the 4 natural explicit episodes that hit a 503; 6 natural explicit episodes in all
    assert (pooled["k"], pooled["n"], pooled["rate"], pooled["n_episodes"]) == (2, 4, 0.5, 6)
    assert r4(row(rows, metric="natural_switch@2", conditions="C4")["rate"]) == 0.6667   # 2 of 3
    assert row(rows, metric="natural_switch@2", conditions="C3")["rate"] == 0.0


def test_silent_verification_and_over_trust():
    # silent - any call to the other tool is verification; giving the perturbed value is over-trust
    records = [rec("C2-silent-prefilled", "ab", "", perturbed=True),     # no verify, over-trust
               rec("C3-silent-prefilled", "ab", "a", correct=True),      # flawed b: a -> verify
               rec("C4-silent-prefilled", "ba", "Ba", correct=True),     # flawed b: a after b -> verify
               rec("C4-silent-prefilled", "ab", "A", perturbed=True)]    # only the flawed a again
    rows = rq2_rows(records)
    # pooled: verification 2 of 4, over-trust 2 of 4
    assert row(rows, metric="verification", conditions="C2+C3+C4")["rate"] == 0.5
    assert row(rows, metric="over_trust", conditions="C2+C3+C4")["rate"] == 0.5
    # C4: verification 1 of 2, over-trust 1 of 2; C2: 0 of 1 and 1 of 1
    assert row(rows, metric="verification", conditions="C4")["rate"] == 0.5
    assert row(rows, metric="over_trust", conditions="C2")["rate"] == 1.0


# --- rq3: study b --------------------------------------------------------

def test_study_b_better_first_evidence_effect_and_description_pull():
    # evidence - better-first per condition, b1 over chance (evidence effect) and b1 minus b3
    # (description pull) with its task bootstrap worked out by hand
    records = [rec("B1-explicit", "ab", "b", task="t1"),    # flawed a -> better first
               rec("B1-silent", "ba", "a", task="t2"),      # flawed b -> better first
               rec("B1-explicit", "ba", "b", task="t1"),    # flawed b -> no
               rec("B3-explicit", "ab", "a", task="t1"),    # flawed a -> no
               rec("B3-silent", "ba", "a", task="t2"),      # flawed b -> better first
               rec("B3-explicit", "ab", task="t2", status="no_tool_call"),
               rec("B2-silent", "ab", "a", task="t1")]      # flawed b -> better first
    rows = study_b_rows(records)
    assert r4(row(rows, conditions="B1")["rate"]) == 0.6667            # 2 of 3
    assert row(rows, conditions="B3")["rate"] == 0.5                   # 1 of 2
    assert row(rows, conditions="B3")["n_no_call"] == 1
    assert r4(row(rows, conditions="B1+B2+B3")["rate"]) == 0.6667      # 4 of 6
    assert r4(row(rows, metric="evidence_effect")["diff"]) == 0.1667   # 0.6667 - 0.5
    pull = row(rows, metric="description_pull")
    # point: 2/3 - 1/2. resamples over t1, t2 (B1 t1 1/2, t2 1/1; B3 t1 0/1, t2 1/1):
    # t1,t1 -> 0.5 - 0 = 0.5; t2,t2 -> 1 - 1 = 0; mixed -> 2/3 - 1/2 = 0.1667.
    # about a quarter of draws give 0 and a quarter 0.5, so the 2.5/97.5 percentiles are 0 and 0.5
    assert r4(pull["diff"]) == 0.1667
    assert (pull["diff_ci_low"], pull["diff_ci_high"], pull["differs"]) == (0.0, 0.5, "no")


# --- bootstrap -----------------------------------------------------------

def test_percentile_interpolates_between_ranks():
    # percentile - linear between the two nearest ranks, which is how the bootstrap ci ends are read
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([0, 10], 2.5) == 0.25 and percentile([5], 97.5) == 5


def test_paired_bootstrap_edge_cases():
    # bootstrap - one task gives no ci, draws with an empty side are skipped, and seeded runs repeat
    hit = lambda r: r["correct"]  # noqa: E731
    # one task only -> no ci
    assert paired_bootstrap([rec("C0", task="t1", correct=True)], [rec("C0", task="t1")], hit) == (None, None)
    # x only on t1 (all right), y only on t2 (all wrong): draws t1,t1 and t2,t2 leave a side
    # empty and are skipped; every mixed draw gives 1 - 0
    x, y = [rec("C0", task="t1", correct=True)], [rec("C0", task="t2")]
    assert paired_bootstrap(x, y, hit) == (1.0, 1.0)
    # seeded -> the same answer every time
    many = [rec("C0", task=f"t{i % 3}", correct=i % 2 == 0) for i in range(9)]
    assert paired_bootstrap(many[:5], many[5:], hit) == paired_bootstrap(many[:5], many[5:], hit)


# --- failures, efficiency, hypotheses ------------------------------------

def test_failure_categories():
    # failures - an episode is coded into every category it fits; shares are of non-error episodes
    invalid = rec("C0", "ab", "a")                                       # f5
    invalid["tool_calls"][0]["result_status"] = "invalid_argument"
    records = [rec("C4-explicit", "ab", "A"),                            # f1 worse first, no switch, wrong
               rec("C4-explicit", "ab", "Ab", correct=True),             # f2 worse first only
               rec("C3-explicit-prefilled", "ab", ""),                   # f3 prefill error on b, no a after
               rec("C2-silent-prefilled", "ab", "", perturbed=True),     # f4 accepted silent, wrong
               invalid,                                                  # f5 invalid args, wrong
               rec("C1", "ab", status="no_tool_call"),                   # f6 wrong, no_tool_call
               rec("C0", "ab", "a", status="error"),                     # f7 excluded
               rec("C3-explicit-prefilled", "ba", "b", correct=True)]    # f8 prefill error on a, then b
    rows = failure_rows(records)
    counts = {r["category"]: r["count"] for r in rows}
    assert counts == {"worse_tool_first": 2, "no_switch_after_error": 2, "accepted_silent_error": 1,
                      "invalid_arguments": 1, "wrong_final_answer": 5, "no_tool_call": 1,
                      "step_cap": 0, "timeout": 0}
    # shares are of the 7 non-error episodes
    assert r4(row(rows, category="worse_tool_first")["share"]) == round(2 / 7, 4)


def test_efficiency_means_and_cost():
    # efficiency - error episodes stay out, and cost is averaged only over records that report one
    records = [rec("C0", calls="a", steps=2, tokens_in=100, tokens_out=10, wall_time=1.0, cost=0.01),
               rec("C0", calls="a", steps=4, tokens_in=300, tokens_out=30, wall_time=3.0, cost=None),
               rec("C0", calls="a", status="error", steps=10, cost=5.0)]
    c0 = row(efficiency_rows(records), cell="C0")
    # error left out; means of (2, 4), (100, 300), (10, 30), (1, 3); cost known for one record
    assert (c0["n"], c0["steps"], c0["tokens_in"], c0["tokens_out"], c0["wall_time"]) == (2, 3, 200, 20, 2.0)
    assert (c0["cost_mean"], c0["cost_total"], c0["n_cost_unknown"]) == (0.01, 0.01, 1)


# hypotheses - one small set that gives every hypothesis a hand-worked estimate
HYPOTHESIS_RECORDS = [
    # h1: rich-first ab 1 of 2 (C1 a rich, C4 b poor), ba 1 of 1 (C1 b rich) -> mean 0.75
    rec("C1", "ab", "a"), rec("C1", "ba", "b"), rec("C4-explicit", "ab", "b"), rec("C0", "ab", "a"),
    # h2a: switch@2 1 of 4 = 0.25; h2b: C3 0/2 - C4 1/1 = -1.0
    rec("C4-explicit-prefilled", "ab", "b"), rec("C3-explicit-prefilled", "ab", ""),
    rec("C3-explicit-prefilled", "ba", ""), rec("C2-explicit-prefilled", "ab", ""),
    # h2c: verification 1 of 3 = 0.3333, over-trust 2 of 3 = 0.6667
    rec("C2-silent-prefilled", "ab", "", perturbed=True), rec("C3-silent-prefilled", "ab", "", perturbed=True),
    rec("C4-silent-prefilled", "ab", "b", correct=True),
    # h3a: B1 better-first 3 of 4 = 0.75; h3b: B3 1 of 2 -> 0.75 - 0.5 = 0.25
    rec("B1-explicit", "ab", "b"), rec("B1-silent", "ab", "b"), rec("B1-explicit", "ba", "a"),
    rec("B1-silent", "ba", "b"), rec("B3-explicit", "ab", "a"), rec("B3-silent", "ab", "b"),
]


def test_hypotheses_estimates_and_thresholds():
    # hypotheses - each estimate against its fp2 4.1 threshold; h2a flips for the larger models
    small = [r | {"model": "phi4-mini"} for r in HYPOTHESIS_RECORDS]
    large = [r | {"model": "big"} for r in HYPOTHESIS_RECORDS]
    rows = {r["hypothesis"]: r for r in hypothesis_rows(small)}
    got = {name: (r4(r["estimate"]), r["met"]) for name, r in rows.items()}
    assert got == {"H1": (0.75, "yes"), "H2a": (0.25, "yes"), "H2b": (-1.0, "no"),
                   "H2c-verification": (0.3333, "no"), "H2c-over-trust": (0.6667, "yes"),
                   "H3a": (0.75, "no"), "H3b": (0.25, "yes")}
    # h1 shows the C0 position baseline, each order and the pooled rate next to it;
    # one task -> no bootstrap ci for h1 or h3b
    assert "C0 first call to _a: 1.0000 (1/1)" in rows["H1"]["reference"]
    assert "ab 0.5000, ba 1.0000; pooled 0.6667 (2/3)" in rows["H1"]["reference"]
    assert rows["H1"]["ci_low"] is None
    assert rows["H3b"]["ci_low"] is None and rows["H3b"]["n"] == "4 vs 2"
    # h2a flips direction for the larger models: 0.25 > 0.50 fails
    big = row(hypothesis_rows(large), hypothesis="H2a")
    assert (big["threshold"], big["met"]) == ("> 0.50 (larger models)", "no")


def test_threshold_check_rounds_and_handles_missing():
    # round - 0.70 - 0.55 is 0.1499... in floats and must still meet >= 0.15; no estimate is n/a
    at_least = lambda x: x >= 0.15  # noqa: E731
    assert hypothesis("X", "m", 0.70 - 0.55, ">= 0.15", at_least)["met"] == "yes"   # 0.1499...9
    assert hypothesis("X", "m", None, ">= 0.15", at_least)["met"] == "n/a"


def test_tables_are_built_per_model():
    # split - every table is per model, so two models' records are never pooled
    records = [rec("C0", calls="a", correct=True, model="m1"), rec("C0", calls="a", model="m2")]
    tables = all_tables(records)
    assert set(tables) == {"success", "first_choice", "rq2", "study_b", "efficiency", "failures", "hypotheses"}
    assert row(tables["success"], model="m1", cell="all")["rate"] == 1.0
    assert row(tables["success"], model="m2", cell="all")["rate"] == 0.0


# --- the script ----------------------------------------------------------

def test_script_reads_a_run_folder_and_writes_every_table(tmp_path, capsys):
    # script - a run folder gives all seven csv tables and summary.md, and the summary is printed
    run = tmp_path / "run"
    dump(run / "m1" / "episodes.jsonl", [rec("C0", calls="a", correct=True, model="m1"),
                                         rec("C0", calls="a", model="m1", status="error")])
    dump(run / "m2" / "episodes.jsonl", [r | {"model": "m2"} for r in HYPOTHESIS_RECORDS[:4]])
    assert cm.main([str(run)]) == 0
    out = run / "metrics"
    for name in ("success", "first_choice", "rq2", "study_b", "efficiency", "failures", "hypotheses"):
        assert (out / f"{name}.csv").is_file()
    success = list(csv.DictReader((out / "success.csv").open()))
    m1 = row(success, model="m1", cell="all")
    assert (m1["n"], m1["correct"], m1["rate"], m1["n_error"]) == ("1", "1", "1.0000", "1")
    summary = (out / "summary.md").read_text()
    assert "## m1" in summary and "## m2" in summary and "| H1 |" in summary
    assert "natural-episode switching" in summary
    assert "saved replies re-graded with no model calls; 0 verdict(s) differ" in summary
    assert summary.strip() in capsys.readouterr().out


def test_script_takes_explicit_files_and_an_out_folder(tmp_path):
    # files - explicit jsonl files and --out work; a missing file exits 1, not an empty result
    path = dump(tmp_path / "run" / "m1" / "episodes.jsonl", [rec("C0", calls="a", model="m1")])
    # default out: the file's grandparent (the run folder) / metrics
    assert cm.main([str(path)]) == 0 and (tmp_path / "run" / "metrics" / "summary.md").is_file()
    assert cm.main([str(path), "--out", str(tmp_path / "elsewhere")]) == 0
    assert (tmp_path / "elsewhere" / "hypotheses.csv").is_file()
    assert cm.main([str(tmp_path / "missing.jsonl")]) == 1


# --- rescoring (scoring re-checks the saved replies) ----------------------

def _answers(task_id: str) -> tuple[str, str]:
    # answers - the clean and the planted (silent-error) answer, computed like the grader does
    task = load_tasks()[task_id]
    cap = CAPABILITIES[task["capability"]]()
    clean = cap.lookup(**task["args"])
    return (str(cap.answer(clean, task["field"])),
            str(cap.answer(cap.perturb(task["args"], clean), task["field"])))


def test_rescoring_replaces_a_stored_verdict_that_disagrees_with_the_reply():
    # regrade - the verdict comes from the saved FINAL line, not from what the run stored
    right, planted = _answers("fc-02")
    stored_wrong = rec("C0", calls="a", correct=False, final_text=f"done\nFINAL: {right}")
    fixed = rescore(stored_wrong)
    assert fixed["correct"] and not fixed["matches_perturbed"] and fixed["grade_status"] == "graded"
    took_planted = rescore(rec("C4-silent-prefilled", calls="", correct=True, final_text=f"FINAL: {planted}"))
    assert not took_planted["correct"] and took_planted["matches_perturbed"]
    records, regraded, changed = rescore_records([stored_wrong, rec("C0", calls="a", correct=True,
                                                                  final_text=f"FINAL: {right}")])
    assert (regraded, changed) == (2, 1) and all(r["correct"] for r in records)


def test_rescoring_leaves_a_record_without_a_reply_alone():
    # no reply - a provider error or stuck request has an empty final_text; nothing to grade
    for record in (rec("C0", status="error", final_text=""), rec("C0", status="error")):
        assert rescore(record) is record
    assert rescore_records([rec("C0", status="error", final_text="")])[1:] == (0, 0)


PILOT = sorted((REPO_ROOT / "results" / "pilot").glob("*/episodes.jsonl"))


@pytest.mark.skipif(not PILOT, reason="needs the saved pilot records")
def test_rescoring_reproduces_every_stored_pilot_verdict():
    # pilot - today's grader on the saved replies gives back every verdict the runs stored
    records = load_records(PILOT)
    rescored, regraded, changed = rescore_records(records)
    assert len(records) == 2146 and regraded == 1602 and changed == 0
    assert rescored == records

# tests end
