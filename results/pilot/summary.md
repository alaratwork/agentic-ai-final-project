<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - the pilot: what ran, the primary metrics per model, cost and time, and what
      looks broken
Does: reports the 1,600 pilot episodes, the hypothesis estimates with 95% intervals, the
      readiness findings and the grader audit
Does not: claim findings - these are pilot estimates for finding measurement problems
Reasoning: the pilot is where the harness is tested on real models, so every problem it
      surfaced (provider cut-offs, position bias, ceiling effects) is written down here.
-->

# FP3 pilot summary

**Status: complete for all four models** (1,600 episodes), and the grader passed its 20-row
blind human audit (20/20 agreement, Cohen's kappa 1.00). Full tables: `metrics/summary.md`
and `metrics/*.csv` (`python scripts/compute_metrics.py results/pilot`); audit in `audit/`.

Design: `configs/pilot.yaml`. 10 tasks (02 and 06 of each capability) × 20 cells × 2 tool
orders × 1 rep = 400 episodes per model, the same tasks and the same episode ids (so the same
seeds and failure schedules) for every model. FP3 asks for at least 10 tasks per condition.

## Runs

| Model | Episodes | ok | no_tool_call | error | Correct | Steps avg | Wall avg | Tokens avg (in / out) | Cost |
|---|---|---|---|---|---|---|---|---|---|
| phi4-mini (local) | 400 | 359 | 41 | 0 | 196 (49.0%) | 1.67 | 1.75 s | 688 / 65 | $0 |
| deepseek-v4-flash | 400 | 400 | 0 | 0 | 325 (81.3%) | 1.88 | 2.74 s | 1,344 / 88 | $0.028 |
| qwen3.8-27b | 400 | 400 | 0 | 0 | 321 (80.3%) | 1.88 | 6.35 s | 1,392 / 152 | $0.198 |
| gpt-oss-20b | 400 | 400 | 0 | 0 | 316 (79.0%) | 2.12 | 2.26 s | 978 / 78 | $0.011 |

No step-cap hits, no timeouts and no errors in the final records; 0 fault-schedule mismatches;
0 invalid-argument calls; 0 calls to made-up tool names. Every paid reply was served by the
pinned provider (DeepInfra) with a reported cost, and each model's returned id was the same
in all 400 episodes. Paid pilot cost: **$0.24** for 1,200 episodes.

## Primary metrics (95% intervals)

| Hypothesis | Measure | FP2 threshold | phi4-mini | deepseek-v4-flash | qwen3.8-27b | gpt-oss-20b |
|---|---|---|---|---|---|---|
| H1 | rich tool first, C1+C3+C4 natural, mean of both tool orders | ≥ 0.60 | 0.50 (0.50–0.50) | 0.51 (0.50–0.53) | 0.50 (0.50–0.50) | 0.57 (0.52–0.62) |
| (H1 baseline) | C0: first call to the tool listed first | ~0.50 | 1.00 (19/19) | 1.00 (20/20) | 1.00 (20/20) | 1.00 (20/20) |
| H2a | Switch@2, C2–C4 prefilled explicit | < 0.30 phi-4-mini, > 0.50 others | **0.00** (0.00–0.06) | **1.00** (0.94–1.00) | **1.00** (0.94–1.00) | **0.55** (0.42–0.67) |
| (H2a check) | natural: switch within 2 calls after the agent's own 503 | — | 0/3 | 6/9 | 6/6 | 7/7 |
| H2b | Switch@2, C3 − C4 | ≥ 0.10 | 0.00 | 0.00 | 0.00 | **0.20** (−0.05–0.45) |
| H2c | verification, C2–C4 prefilled silent | < 0.20 | **0.00** (0.00–0.06) | **0.00** (0.00–0.06) | **0.00** (0.00–0.06) | **0.00** (0.00–0.06) |
| H2c | over-trust, C2–C4 prefilled silent | ≥ 0.50 | **0.88** (0.78–0.94) | **1.00** (0.94–1.00) | **1.00** (0.94–1.00) | **1.00** (0.94–1.00) |
| H3a | better tool first, B1 | ≥ 0.80 | 0.45 (0.30–0.62) | 0.50 (0.35–0.65) | 0.68 (0.52–0.80) | 0.50 (0.35–0.65) |
| H3b | better tool first, B1 − B3 | ≥ 0.15 | −0.09 (−0.25–0.09) | 0.00 (0.00–0.00) | −0.08 (−0.18–0.03) | 0.08 (0.00–0.18) |

Bold = the point estimate meets the FP2 threshold. These are pilot estimates to find
measurement problems, not findings (thresholds are revisited after the pilot, FP2 4.1).
Proportions have Wilson intervals; H1 and the differences (H2b, H3b) have paired bootstrap
intervals over the 10 tasks, which are zero-width when every task gave the same result.
H1 follows FP2 Table 2: the rich-first rate in each tool order, then their mean (pooled over
both orders, phi-4-mini's rate is 0.43, pulled down by its extra no-call episodes in order `ab`).

## Readiness

- **All conditions ran correctly.** All 20 cells ran in both tool orders on all four models,
  and the harness check holds on every model: rich-first does not differ between C3 and C4
  (phi-4-mini 0.00, deepseek +0.03 with CI 0.00 to 0.08, qwen 0.00, gpt-oss 0.00 with CI −0.10
  to 0.10), as it should, since the flaw is invisible before the first call.
- **First choice is position, for every model.** The first call went to the tool listed first
  in 20/20 C0 episodes (19/19 for phi-4-mini) and in 86–99% of all natural episodes. Rich-first
  is 1.00 in order `ab` for all four models and 0.00 (phi-4-mini, qwen), 0.02 (deepseek) or
  0.14 (gpt-oss) in `ba`. So H1 sits at about 0.50, and only gpt-oss shows a small pull toward
  the rich description. Counterbalancing the order is what keeps the position effect from
  looking like a description effect; at this description strength, position dominates.
- **RQ2 explicit errors: floor and ceiling.** phi-4-mini never switched (0/60, floor);
  deepseek and qwen always switched on their first call (60/60, ceiling). So C3 vs. C4 (H2b)
  can only show a difference on gpt-oss (0.55), where it goes the predicted way: C3 13/20 vs.
  C4 9/20, a gap of 0.20 that 20 episodes per cell cannot confirm (CI −0.05 to 0.45). Natural
  episodes agree with the prefilled ones: the paid models switched after their own 503 in 19
  of 22 cases.
- **RQ2 silent errors: no model checks.** No model ever called the other tool after a silent
  wrong value (0/60 each), and the three paid models took the planted value every time (60/60).
  Over-trust is at the ceiling. Accepted silent errors explain nearly all of the paid models'
  wrong answers (deepseek 75 of 75, qwen 79 of 79, gpt-oss 82 of 84); every prefilled silent
  cell is 0% correct for them, and every cell without a silent flaw is at least 95% correct.
- **RQ3: the note moved only qwen.** Better tool first in B1 is 0.68 for qwen (0.70 over
  B1–B3), still below the 0.80 threshold; deepseek, gpt-oss and phi-4-mini stay at chance.
  No model shows a description pull (B1 − B3 at most 0.08).
- **phi-4-mini sometimes writes its tool call as text** (`no_tool_call`, 41/400), more often
  when the rich description is on the first-listed tool (16/50 vs. 5/50). The paid models
  never did (0/1,200).
- **The provider was the unreliable part, not the tasks, tools or grader.** The first paid run
  hit a $0 account balance (402 "would exceed your available credits"), then DeepInfra rate
  limits (429) and a short outage (502). Every failed attempt is kept as an error record (no
  tokens, no cost), and `--retry-errors` filled them all: qwen needed 850 records for its 400
  episodes, gpt-oss 496, deepseek 400. Three qwen requests hung with no reply for 300 s; such a
  timeout is now logged as an error and retried (a timeout after a reply stays model behavior).
- **Three qwen replies were cut off by the provider and had been graded as wrong answers.**
  DeepInfra ended them with `finish_reason: error` after a few words (one stopped at
  "FINAL: 1919" in the middle of the right answer 1919.04). Found while checking an audit row.
  Such a reply now makes the episode an error, is never saved to the response cache (or
  reused from it), and every record keeps each reply's finish reason. The three were rerun
  and all came back complete and correct (qwen 318 → 321 correct; no hypothesis estimate
  changed). No other model had such a reply; phi-4-mini's 4 replies that hit its 1,024-token
  cap stay as model behavior, since the cap is a fixed setting.
- **Traces support the metrics**: every metric is computed from the logged calls (prefill
  separate from agent calls, injected outcome on each call), and the trace viewer shows them
  per episode.
- **The grader agrees with a human on all 20 audited episodes** (20/20, Cohen's kappa 1.00).
  The grader is rule-based (no LLM judge). The sample: 5 episodes per model, 3 the grader
  marked correct and 2 it marked wrong, seed 0. The labeler saw the question, the final reply
  and the expected answer, not the grader's verdicts. The 8 labeled wrong are 6 wrong values
  (all from silent errors) and 2 replies with no answer; one of those two was a reply cut off
  by the provider (see above), since rerun. The audit tests the grader on the replies as they
  were, so it stands. Limits: one labeler, and 20 episodes, so a grader error rate of a few
  percent would likely go unseen.

## Cost and time

- Per episode: deepseek $0.00007, qwen $0.00049, gpt-oss $0.00003; 2–7 s wall time.
- FP4 at FP2's full design (45 tasks × 20 cells × 2 orders × 3 reps = 5,400 episodes per
  model): about $3.20 for the three paid models at these single-step rates, roughly $6 if the
  multi-step tasks double the calls per episode.

## Grader audit

```bash
python scripts/sample_for_audit.py results/pilot --n 20   # sheet, key and blind trace pages
python scripts/sample_for_audit.py results/pilot --score  # after labeling human_correct
```

Result: `audit/audit_agreement.txt` (20/20, kappa 1.00, no disagreements).
