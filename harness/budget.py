# file:     harness/budget.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  read the provider-reported cost of each reply and stop a run at its budget
# updated:  2026-11-29

# fp2 4.3: "a budget guard sums provider-reported tokens and cost per model and
# halts a batch at a set limit". the guard counts only real provider spend:
# replies served from the response cache are free. it is checked before each
# episode starts, so a run can pass the limit by at most the episodes running.

from __future__ import annotations

import threading
from collections import defaultdict

from langchain_core.messages import AIMessage


def message_cost(message: AIMessage, provider: str) -> float | None:
    # cost - what the provider says this reply cost; local models are free.
    # None means a paid provider reported no cost (phase 11 sets the field)
    if provider == "ollama":
        return 0.0
    usage = (message.response_metadata or {}).get("token_usage") or {}
    cost = usage.get("cost")
    return float(cost) if cost is not None else None


class BudgetGuard:
    """running total of new provider spend; says when the run must stop."""

    def __init__(self, limit_usd: float | None = None):
        self.limit = limit_usd
        self.spent: dict[str, float] = defaultdict(float)   # per model, usd
        self.unknown = 0                                     # paid replies with no reported cost
        self._lock = threading.Lock()                        # workers add records in parallel

    @classmethod
    def from_records(cls, limit_usd: float | None, records: list[dict]) -> BudgetGuard:
        # resume - spend from earlier, interrupted invocations of the same run counts
        guard = cls(limit_usd)
        for record in records:
            guard.add(record)
        return guard

    def add(self, record: dict) -> None:
        with self._lock:
            self.spent[record["model"]] += record.get("cost_new") or 0.0
            self.unknown += record.get("cost_unknown") or 0

    def total(self) -> float:
        with self._lock:
            return sum(self.spent.values())

    def stop_reason(self) -> str | None:
        # stop - unseen spend cannot be guarded, and the limit is the limit
        if self.unknown:
            return (f"{self.unknown} paid repl{'y' if self.unknown == 1 else 'ies'} came back "
                    "with no reported cost, so the budget cannot be guarded")
        # (a run that has spent nothing never stops, so a $0 limit still runs local models)
        total = self.total()
        if self.limit is not None and total > 0 and total >= self.limit:
            return f"budget reached: ${total:.4f} of ${self.limit:.2f}"
        return None
