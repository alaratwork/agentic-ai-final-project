# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - prints all rich and poor descriptions, fails if one breaks the equivalence rules
# Does: renders every capability's description in both styles as the model sees it, with
#       its word and line count, runs the equivalence check on each capability, and
#       exits 1 on any problem
# Does not: hold the rules or the text - the check and the rendering are in
#       harness/descriptions.py, the facts and templates in data/; nor judge whether two
#       descriptions read as equal - a person still does that
# Reasoning: the description is the manipulated variable, so rich and poor must carry the
#       same facts and differ only in style (fp2 4.5). tests/test_descriptions.py runs
#       this script, so a description that breaks a rule fails pytest too.
#
# rules (fp2 4.5, phase 6 plan): every fact string in both styles, no banned
# quality/status/example words, poor at most two lines, rich longer than poor.
# this is the automated half of the equivalence check; a teammate still reads them.

# imports start
from __future__ import annotations

import sys
from pathlib import Path

# path - make `harness` importable when run as `python scripts/check_descriptions.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from harness.capabilities import CAPABILITIES  # noqa: E402
from harness.descriptions import STYLES, check, render  # noqa: E402
# imports end


# main function start

def main() -> int:
    # main - collect problems instead of stopping at the first, so one run shows them all
    problems = []
    for name in sorted(CAPABILITIES):
        for style in STYLES:
            text = render(name, style)
            # show - each description as the model will see it, with its size
            print(f"=== {name} / {style} ({len(text.split())} words, {len(text.splitlines())} lines)")
            print(text, end="\n\n")
        problems += check(name)
    for problem in problems:
        print(f"FAIL {problem}")
    count = len(CAPABILITIES) * len(STYLES)
    print(f"{'FAILED' if problems else 'PASSED'}: {count} descriptions, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

# main function end
