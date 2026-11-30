# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - forecast capability, the daily high, sky and rain chance by town and date
# Does: looks up a town's forecast for a date (high in celsius and fahrenheit,
#       sky, chance of rain) in app/data/world/forecast.json, and builds the silent
#       wrong answer: the high moved 3.0 to 6.0 degrees, fahrenheit recomputed
# Does not: decide when a call fails (faults.py) or put the tools on a server
#       (base.register_pair); sky and rain chance are never perturbed, since no
#       task grades them
# Reasoning: the first capability built, and the pattern the other four follow.
#       fahrenheit is derived, not stored, so a silent error moves both highs
#       together and cannot be caught from one result (capability_design.md rule 3).
#
# changed 2026-11-22 (archit gupta): stable_int now imported from base.py

# imports start
from __future__ import annotations

import re

from .base import Capability, invalid, not_found, ok, stable_int
# imports end

# useful functions start

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# shift sizes in tenths of a degree - never zero, always visible after normalize
SHIFTS = (30, 35, 40, 45, 50, 55, 60)
PLAUSIBLE_C = (-2.0, 16.0)  # perturbed highs stay inside this december range, in celsius


def to_f(high_c: float) -> float:
    # derive - fahrenheit from celsius, one decimal
    return round(high_c * 9 / 5 + 32, 1)


class ForecastCapability(Capability):
    name = "forecast"
    tool_stem = "forecast_lookup"

    def signature(self):
        # define - parameter names and types are the tool schema
        def forecast_lookup(town: str, date: str) -> dict:
            """schema stub only; never called"""
        return forecast_lookup

    def lookup(self, town: str, date: str) -> dict:
        # validate - bad formats are model mistakes, never faults
        if not isinstance(town, str) or not town.strip():
            return invalid("town must be a town name, e.g. 'Brennick'")
        if not isinstance(date, str) or not DATE_RE.match(date.strip()):
            return invalid("date must be YYYY-MM-DD, e.g. '2026-12-01'")
        # match - case-insensitive, identical for a and b
        key, day = town.strip().lower(), date.strip()
        rows = [e for e in self.world["forecasts"] if e["town"].lower() == key]
        if not rows:
            return not_found(f"no forecasts for town '{town}'")
        entry = next((e for e in rows if e["date"] == day), None)
        if entry is None:
            return not_found(f"no forecast for '{town}' on {day}")
        # return - cast so json ints never leak through as a different type
        high_c = float(entry["high_c"])
        return ok(town=entry["town"], date=entry["date"], high_c=high_c,
                  high_f=to_f(high_c), condition=entry["condition"],
                  precip_pct=int(entry["precip_pct"]))

    def perturb(self, args: dict, result: dict) -> dict:
        # seed - from the canonical result, so 'brennick' and 'Brennick' agree
        seed = stable_int(self.name, result["town"], result["date"])
        delta = SHIFTS[seed % len(SHIFTS)] / 10
        sign = 1 if (seed >> 8) % 2 else -1
        # shift - flip direction if the first choice leaves december range
        high_c = round(result["high_c"] + sign * delta, 1)
        if not PLAUSIBLE_C[0] <= high_c <= PLAUSIBLE_C[1]:
            high_c = round(result["high_c"] - sign * delta, 1)
        # recompute - high_f follows the perturbed source; sky and rain untouched
        return {**result, "high_c": high_c, "high_f": to_f(high_c)}

# useful functions end
