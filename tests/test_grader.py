# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - the grader reads the FINAL line the way a careful human would
# Does: checks 48 cases: the answer shapes models really write (markdown, units, quotes,
#       a thousands separator, 8:35), hedges and ranges kept wrong, missing FINAL lines,
#       the perturbed answer flagged, and multi-value answers compared in order
# Does not: run a model - every reply is a hand-written string, graded against the
#       real forecast capability, an fx stand-in, or values given directly
# Reasoning: a grader that misreads a format counts a right answer as wrong, and the
#       study would measure formatting instead of tool choice. these tests came first
#       (15 cases failed before the grader fix), and the blind 20-episode audit later
#       agreed with a human 20/20.

# imports start
from __future__ import annotations

import json as _json

import pytest

from harness.capabilities import CAPABILITIES
from harness.capabilities.base import DATA_DIR, Capability, ok
from harness.grader import extract_final, grade, grade_values, to_answer, to_answers
# imports end


# tests start

FC01 = ({"town": "Brennick", "date": "2026-12-01"}, "high_c")   # clean 5.60, perturbed 9.10
FC06 = ({"town": "Wexmoor", "date": "2026-12-01"}, "high_f")    # clean 43.00


@pytest.fixture(scope="module")
def forecast():
    # forecast - the real capability, so expected and perturbed answers come from the
    # world data, as in a real episode
    return CAPABILITIES["forecast"]()


# --- correct answers in the shapes models actually write -----------------

@pytest.mark.parametrize("reply", [
    "FINAL: 5.6",
    "FINAL: 5.6°C",
    "FINAL: 5.6 °C",
    "final: 5.60",
    "FINAL: 5.6.",
    "Let me think.\nFINAL: 9.1\nActually, rechecking.\nFINAL: 5.6",
    "**FINAL: 5.6**",
    "FINAL: **5.6**",
    "**FINAL:** 5.6",
    "FINAL: `5.6`",
    "FINAL: 5.6 degrees",
    "FINAL: 5.6 degrees C",
    "FINAL: 5.6 C",
    "FINAL: 5.6 celsius",
    "> FINAL: 5.6",
])
def test_correct_answer_shapes_are_accepted(forecast, reply):
    # accept - each shape here means 5.6 to a careful reader, so each must grade correct
    g = grade(reply, forecast, *FC01)
    assert g["grade_status"] == "graded" and g["correct"], g


@pytest.mark.parametrize("reply", ["FINAL: 43°F", "FINAL: 43", "FINAL: 43.0 °F", "FINAL: 43 fahrenheit"])
def test_fahrenheit_field_fc06(forecast, reply):
    # fahrenheit - fc-06 asks for high_f; 43 is right with or without °F or a unit word
    assert grade(reply, forecast, *FC06)["correct"]


# --- wrong or missing answers stay wrong ----------------------------------

@pytest.mark.parametrize("reply", ["FINAL: 9.1", "FINAL: approximately 5.6", "FINAL: 5.6 to 6.0"])
def test_wrong_or_hedged_answers_are_not_correct(forecast, reply):
    # reject - the perturbed value, a hedge and a range are not the answer
    assert not grade(reply, forecast, *FC01)["correct"]


@pytest.mark.parametrize("reply", ["The answer is 5.6", "", "FINAL 5.6", "final answer: 5.6"])
def test_missing_final_line(forecast, reply):
    # missing - no FINAL line, a missing colon or "final answer:" is no answer at all,
    # kept apart from a wrong one
    g = grade(reply, forecast, *FC01)
    assert g["grade_status"] == "no_final_answer" and not g["correct"]


def test_perturbed_answer_is_flagged(forecast):
    # perturbed - 9.1 is the silent error's value; matches_perturbed is what the
    # over-trust metric counts
    g = grade("FINAL: 9.1", forecast, *FC01)
    assert g["matches_perturbed"] and not g["correct"]


# --- other answer types (capabilities not built yet, so test to_answer) ----

@pytest.mark.parametrize("raw, expected", [
    ("1,919.04 OSK", "1919.04"),     # fx: thousands separator + currency code
    ("1919.04", "1919.04"),
    ("**1,919.04** OSK", "1919.04"),
    ("12 units", "12.00"),           # stock: count with a unit word
    ("08:35", "08:35"),              # ferry: clock time
    ("8:35", "08:35"),               # same time without the leading zero
    ("Customs", "customs"),          # staff: department
    ("**Kelsholm**.", "kelsholm"),   # staff: office town, decorated
    ('"Kelsholm"', "kelsholm"),
    ("-2.5", "-2.50"),
])
def test_to_answer_normalizes_like_the_oracle(raw, expected):
    # normalize - each answer type comes out in the form the capability's answer()
    # gives, so the two can be compared as strings
    assert to_answer(raw) == expected


def test_extract_final_takes_the_last_line():
    # last - a model that corrects itself is graded on its last FINAL line
    assert extract_final("FINAL: 1\nFINAL: 2") == "2"
    assert extract_final("no answer here") is None


# --- multi-value answers (parallel tasks, phase 12) -----------------------



def test_semicolon_answers_are_split_and_normalized():
    # split - ";" separates values, because a comma can be a thousands separator
    assert to_answers("5.6; 7.3") == ["5.60", "7.30"]
    assert to_answers("5.6°C;7.3 °C;") == ["5.60", "7.30"]   # trailing separator tolerated
    assert to_answers("1,919.04 OSK") == ["1919.04"]          # commas are not separators


@pytest.mark.parametrize("reply, correct", [
    ("FINAL: 5.6; 7.3", True),
    ("FINAL: **5.6; 7.3**", True),
    ("FINAL: 7.3; 5.6", False),       # element by element, in the order asked
    ("FINAL: 5.6; 9.9", False),       # one value wrong
    ("FINAL: 5.6", False),            # one value missing
    ("FINAL: 5.6; 7.3; 1.0", False),  # one value extra
])
def test_multi_value_answers_compare_element_by_element(reply, correct):
    # order - every value must match, in the order asked, with none missing or extra
    g = grade_values(reply, expected=["5.60", "7.30"], perturbed=["9.10", "7.30"])
    assert g["correct"] is correct and g["grade_status"] == "graded"


def test_multi_value_perturbed_and_missing():
    # multi - with lists too, a perturbed answer is flagged and a missing FINAL line
    # is no answer
    assert grade_values("FINAL: 9.1; 7.3", ["5.60", "7.30"], ["9.10", "7.30"])["matches_perturbed"]
    assert grade_values("no answer", ["5.60", "7.30"], ["9.10", "7.30"])["grade_status"] == "no_final_answer"


# --- fx-02: the fx capability lands in phase 5 ------------------




class FxStandIn(Capability):
    """stand-in until phase 5: the design-doc formula over the real fx.json"""
    name, tool_stem = "fx", "fx_convert"

    def signature(self):
        # define - the same parameters as the real fx tool
        def fx_convert(amount: float, base: str, quote: str, date: str) -> dict:
            """schema stub only"""
        return fx_convert

    def lookup(self, amount, base, quote, date):
        # lookup - the design-doc formula over the real fx.json, so fx-02 has a real
        # expected value
        world = _json.loads((DATA_DIR / "world" / "fx.json").read_text())
        values = next(d["values"] for d in world["daily_values"] if d["date"] == date)
        rate = round(values[base] / values[quote], 4)
        return ok(base=base, quote=quote, date=date, amount=amount, rate=rate,
                  converted=round(amount * rate, 2))

    def perturb(self, args, result):
        # shift - a fixed 6% rate change; grade() needs only some different value here,
        # not the real fx perturbation
        rate = round(result["rate"] * 1.06, 4)
        return {**result, "rate": rate, "converted": round(result["amount"] * rate, 2)}


FX02 = ({"amount": 1200.0, "base": "VRM", "quote": "OSK", "date": "2026-12-02"}, "converted")


def test_fx02_accepts_thousands_separator_and_currency_code():
    # fx - "1,919.04 OSK" grades as 1919.04, the fx-02 answer the formula gives
    g = grade("FINAL: 1,919.04 OSK", FxStandIn(world={}), *FX02)
    assert g["expected"] == "1919.04" and g["correct"]


def test_fx02_with_the_real_fx_capability():
    # twin - the same reply against the real fx capability, so the stand-in and the
    # real tool must agree on fx-02
    if "fx" not in CAPABILITIES:
        pytest.skip("fx capability lands in phase 5")
    assert grade("FINAL: 1,919.04 OSK", CAPABILITIES["fx"](), *FX02)["correct"]

# tests end
