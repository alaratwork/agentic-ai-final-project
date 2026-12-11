# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - the budget guard reads cost per reply and stops a run at its limit
# Does: checks that local replies are free, paid ones report their cost, the
#       guard stops at the limit or on an unreported cost, and spend from an
#       interrupted run still counts after a resume
# Does not: call a real provider - every reply is a hand-built message
# Reasoning: a paid run that overshoots its budget costs real money, so the
#       stop rule is tested on its own, away from the runner.

# imports start
from __future__ import annotations

from langchain_core.messages import AIMessage

from evals.budget import BudgetGuard, message_cost
# imports end


# useful functions start

def _record(cost_new=0.0, unknown=0, model="m"):
    # record - only the three fields the guard reads
    return {"model": model, "cost_new": cost_new, "cost_unknown": unknown}

# useful functions end


# tests start

def test_local_replies_are_free_and_paid_ones_report_cost():
    # cost - ollama is always $0; a paid reply with no cost field is None, not $0
    reply = AIMessage(content="x", response_metadata={"token_usage": {"cost": 0.0021}})
    assert message_cost(reply, "ollama") == 0.0
    assert message_cost(reply, "openrouter") == 0.0021
    assert message_cost(AIMessage(content="x"), "openrouter") is None


def test_vllm_replies_are_free_so_the_guard_never_stops_them():
    # vllm - the fp4 gpu models report no cost; they cost $0, not an unknown amount,
    # so the record the runner builds from them never trips the guard
    from evals.runner import cache_fields
    assert message_cost(AIMessage(content="x"), "vllm") == 0.0
    fields = cache_fields(None, {"messages": [AIMessage(content="x")] * 2}, "vllm")
    assert fields["cost_new"] == 0.0 and fields["cost_unknown"] == 0
    guard = BudgetGuard(30.0)
    guard.add({"model": "qwen3-8b", **fields})
    assert guard.stop_reason() is None


def test_guard_stops_once_the_limit_is_reached():
    # limit - two $0.02 replies stay under a $0.05 cap, the third crosses it
    guard = BudgetGuard(0.05)
    for _ in range(2):
        guard.add(_record(0.02))
    assert guard.stop_reason() is None
    guard.add(_record(0.02))
    assert guard.stop_reason().startswith("budget reached: $0.0600 of $0.05")


def test_unknown_paid_cost_stops_the_run():
    # unknown - one unreported paid reply stops the run, however large the budget
    guard = BudgetGuard(10.0)
    guard.add(_record(0.0, unknown=1))
    assert "no reported cost" in guard.stop_reason()


def test_free_runs_never_stop_even_with_a_zero_limit():
    # free - a $0 limit must not block the local model, which spends nothing
    guard = BudgetGuard(0.0)
    for _ in range(100):
        guard.add(_record(0.0))
    assert guard.stop_reason() is None and BudgetGuard(None).stop_reason() is None


def test_spend_from_earlier_invocations_counts_per_model():
    # resume - a rerun after an interruption starts from what was already spent
    guard = BudgetGuard.from_records(1.0, [_record(0.4, model="a"), _record(0.5, model="b"),
                                           _record(0.2, model="a")])
    assert round(guard.spent["a"], 6) == 0.6 and guard.spent["b"] == 0.5
    assert guard.stop_reason().startswith("budget reached")

# tests end
