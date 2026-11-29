# file:     tests/test_budget.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  provider cost is read per reply and the guard stops a run at its limit
# updated:  2026-11-29

from __future__ import annotations

from langchain_core.messages import AIMessage

from harness.budget import BudgetGuard, message_cost


def _record(cost_new=0.0, unknown=0, model="m"):
    return {"model": model, "cost_new": cost_new, "cost_unknown": unknown}


def test_local_replies_are_free_and_paid_ones_report_cost():
    reply = AIMessage(content="x", response_metadata={"token_usage": {"cost": 0.0021}})
    assert message_cost(reply, "ollama") == 0.0
    assert message_cost(reply, "openrouter") == 0.0021
    assert message_cost(AIMessage(content="x"), "openrouter") is None


def test_guard_stops_once_the_limit_is_reached():
    guard = BudgetGuard(0.05)
    for _ in range(2):
        guard.add(_record(0.02))
    assert guard.stop_reason() is None
    guard.add(_record(0.02))
    assert guard.stop_reason().startswith("budget reached: $0.0600 of $0.05")


def test_unknown_paid_cost_stops_the_run():
    guard = BudgetGuard(10.0)
    guard.add(_record(0.0, unknown=1))
    assert "no reported cost" in guard.stop_reason()


def test_free_runs_never_stop_even_with_a_zero_limit():
    guard = BudgetGuard(0.0)
    for _ in range(100):
        guard.add(_record(0.0))
    assert guard.stop_reason() is None and BudgetGuard(None).stop_reason() is None


def test_spend_from_earlier_invocations_counts_per_model():
    guard = BudgetGuard.from_records(1.0, [_record(0.4, model="a"), _record(0.5, model="b"),
                                           _record(0.2, model="a")])
    assert round(guard.spent["a"], 6) == 0.6 and guard.spent["b"] == 0.5
    assert guard.stop_reason().startswith("budget reached")
