# file:     scripts/smoke_openrouter.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  check each paid model end to end on openrouter before the pilot (a few cents)
# updated:  2026-11-29

# runs configs/smoke.yaml (per paid model: one C0 episode and one C4 explicit
# prefilled episode on fc-01) and checks, per model:
#   - the request was accepted (no error record) - this is fp2's "the provider
#     accepts the prefilled history" test, once per model
#   - the C0 episode made a real tool call
#   - the reply came from the pinned provider
#   - openrouter reported a cost for every reply (the budget guard needs it)
#   - a model id came back (logged with every record)
# usage: python scripts/smoke_openrouter.py      (exit code 1 if any check fails)

from __future__ import annotations

import sys
from pathlib import Path

# path - make `harness` importable when run as `python scripts/smoke_openrouter.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from harness.episodes import load_config  # noqa: E402
from harness.logger import read_records  # noqa: E402
from harness.models import MODELS  # noqa: E402
from run_experiment import RESULTS_DIR, episodes_path, latest, run_config  # noqa: E402

SMOKE = REPO_ROOT / "configs" / "smoke.yaml"


def check_model(model: str, records: list[dict]) -> list[tuple[str, bool, str]]:
    # checks - (what, passed, detail) for one model's smoke records
    by_cell = {r["cell"]: r for r in records}
    natural, prefilled = by_cell.get("C0"), by_cell.get("C4-explicit-prefilled")
    pinned = MODELS[model]["provider"].split("/")[0].lower()
    checks = []
    for name, rec in (("C0", natural), ("prefilled", prefilled)):
        ok = rec is not None and rec["status"] != "error"
        checks.append((f"{name} request accepted", ok, (rec or {}).get("error") or (rec or {}).get("status", "missing")))
    calls = len((natural or {}).get("tool_calls", []))
    checks.append(("C0 made a real tool call", calls > 0, f"{calls} call(s), status {(natural or {}).get('status')}"))
    for name, rec in (("C0", natural), ("prefilled", prefilled)):
        served = (rec or {}).get("returned_provider") or ""
        checks.append((f"{name} served by pinned provider", pinned in served.lower(),
                       f"pinned {MODELS[model]['provider']}, served {served or 'unknown'}"))
        cost = (rec or {}).get("cost")
        checks.append((f"{name} cost reported", cost is not None and (rec or {}).get("cost_unknown") == 0,
                       f"${cost:.6f}" if cost is not None else "no cost"))
        checks.append((f"{name} model id returned", bool((rec or {}).get("returned_model_id")),
                       (rec or {}).get("returned_model_id") or "none"))
    return checks


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    config = load_config(SMOKE)
    run_config(config, SMOKE, retry_errors=True)
    failed = 0
    print("\nsmoke checks")
    for model in config["models"]:
        path = episodes_path(RESULTS_DIR, config["name"], model)
        records = list(latest(read_records(path) if path.exists() else []).values())
        print(f"{model}")
        for what, passed, detail in check_model(model, records):
            failed += not passed
            print(f"  {'PASS' if passed else 'FAIL'}  {what:<32} {detail}")
    print(f"\n{'ALL PASSED' if not failed else f'{failed} CHECK(S) FAILED'} - "
          f"{'ready for the paid pilot' if not failed else 'fix before running the paid pilot'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
