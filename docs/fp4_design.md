<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - the FP4 study design, fixed before any FP4 episode runs
Does: states what FP4 runs and why it changed after FP3, every experiment with its cells and
      episode counts, how a toolset is built and ordered, the warning wording, the measures,
      the hypotheses with thresholds, the analysis, and the model, cost and GPU budget
Does not: explain how to run anything - docs/experiment.md and the README do that - or
      report results
Reasoning: the paper has to separate hypotheses set before the experiments from questions
      that came up in the analysis. committing this file before the first FP4 episode gives
      a dated record of which is which; any later change is logged in progress.md with its
      date and reason, and the analyses it touches are reported as exploratory.
-->

# FP4 study design

FP2's hypotheses H1 to H3 stay confirmatory, with the thresholds FP2 set. H4 to H8 below
are new for FP4 and were fixed in this file before any FP4 episode ran. Anything else in
the paper is exploratory and is labeled that way.

## Why the design changed after FP3

The pilot's clearest result was position: with two equivalent tools, every model called
the one listed first in nearly every episode, and a richer description moved first choice
very little. The course feedback on FP3 asked us to study that bias rather than strengthen
the description manipulation, and suggested:

- larger toolsets (2, 10, 20 and 50 tools) with irrelevant tools and tools whose
  functionality overlaps the task's;
- placing the relevant tools at controlled positions;
- testing whether description and reliability information matter more in large toolsets;
- a condition that tells the agent tools can return incorrect results;
- more open-weight models, run on the course's GPU allocation.

One more reason the layouts matter: in FP2's design the tools are always listed a then b,
so "listed first" and "named `_a`" were the same tool in every pilot episode. The pilot
cannot tell a position bias from a letter bias. The layouts below separate them.

### Changes to the FP3 plan for FP4

| FP3 plan | FP4 | Reason |
|---|---|---|
| RQ4: 30 multi-step and parallel tasks | moved to future work | the tasks were not built, and the feedback points to position |
| revise the rich template, two-reviewer check | dropped; `check_descriptions.py` still checks both texts state every fact | feedback: do not focus on strengthening the description manipulation |
| 15 single-step tasks x 3 reps | all 40 single-step tasks x 1 rep | more tasks for about the same n per cell |
| Kaplan-Meier persistence curves | dropped | time; switching is reported as Switch@2 as in FP3 |
| audit 10% of episodes | 100 episodes, stratified by model and experiment, two labelers, Cohen's kappa | 10% is now about 4,600 episodes |
| single-tool baselines, McNemar | kept | they check that the two descriptions are functionally equivalent |

## Experiments

Every experiment uses the 40 single-step tasks and one repetition. Counts are per model.

| Exp | Question | Cells per task | Episodes |
|---|---|---|---|
| E0 single-tool baselines | do the rich and poor tools succeed equally often alone? | rich only, poor only | 80 |
| E1 FP2 design, 2 tools | H1 to H3 as in FP2 | 20 cells x 2 tool orders | 1,600 |
| E2 size x position x description | H4 to H6 | N in {10, 20, 50} x {poor/poor, rich/poor} x 6 layouts | 1,440 |
| E3 reliability note at scale | H7 | N in {10, 20, 50} x {B1, B3} explicit x layouts FL, LF | 480 |
| E4 warning | H8 | N=2: C2-silent-prefilled and C0, with warning, 2 orders; N=20: C2-silent-prefilled with and without warning, layouts FL, LF | 320 |
| Total | | | 3,920 per model |

Baselines that come from other experiments, with no extra episodes:

- N=2 for E2 is E1's C0 (poor/poor) and C1 (rich/poor).
- The no-note control for E3 is E2's poor/poor (for B1) and rich/poor (for B3) episodes at
  the same task, size and layout. This holds for the first call only, which happens before
  any tool fails.
- The N=2, no-warning control for E4 is E1's C2-silent-prefilled.

If time allows after the core experiments are run and scored, we add, in this order:
X1, a second repetition of E2 (1,440); X2, all six layouts in E3 (960 more); X3, all six
layouts at N=20 in E4 (320 more). The runner resumes, so adding them never reruns a core
episode. Each one is reported with the same measures and labeled as added later.

### Models

FP2's four models with FP2's settings: phi-4-mini (Ollama, local), deepseek-v4-flash,
qwen3.8-27b and gpt-oss-20b (OpenRouter, provider pinned). Three new open-weight models
served with vLLM on NCSA Delta: gpt-oss-120b (the larger model of gpt-oss-20b's family),
Qwen3-8B, and one model from another family that passes a six-episode tool-call check.
Each new model runs at a pinned Hugging Face revision; the revision, vLLM version, tool
parser and data type are logged with every run. Decoding stays at temperature 0.5, top_p
1.0 and the step cap at 10. phi-4-mini's context window goes from 8,192 to 16,384 tokens
for every FP4 run, because a 50-tool list does not fit in 8,192; a prompt that still
overflows is logged with status `context_overflow` instead of being cut silently.

## How a toolset is built

**Roles.** Each condition in `conditions.yaml` describes two relevant tools, written for
tool order "ab": role 1 is tool a there (the rich tool in C1 and B3, the flawed tool in C2
and B1) and role 2 is tool b. As in FP2, tool order "ba" gives the tool named `_b`
everything role 1 has.

**Slots.** Slots are numbered from 1. For N tools, first = 1, middle = ceil(N/2) and
last = N, so the middle slot is 5, 10 and 25 for N = 10, 20 and 50. A layout names the slot
of role 1, then role 2: FM, MF, FL, LF, ML and LM, in that fixed order (FL is layout 2 and
LF is layout 3 everywhere).

**Letters.** At N of 10 or more, the tool order is "ab" when the task's index in
`tasks.yaml` plus the layout's index is even, and "ba" otherwise. Every layout then has 20
tasks of each order, every task sees both orders, and the letter is no longer tied to the
listing. At N=2 (E1, and E4's N=2 cells) both tool orders run, as in FP2.

**Other tools.** The N - 2 free slots hold:

- 4 overlapping tools from the task's own capability: same domain, similar names and
  arguments, but none returns the value any task asks for (a test calls each one with every
  task's arguments to check this);
- N - 6 irrelevant tools, drawn without replacement from a fixed pool: the other four
  capabilities' tool pairs and their overlapping tools (24 tools), and at least 24 generic
  decoy tools from unrelated domains.

The draw and the order of the free slots come from the episode's seed, so they differ
between episodes and are identical on every model. Tools from the other capabilities'
pairs get the rich or poor description by a seeded, balanced draw. Overlapping and decoy
tools each have one fixed description, written to cover the length range of our rich and
poor texts (about 30 to 100 words), so the rich relevant tool is not the only long one.

**Faults and the note.** Only the relevant pair can fail, on the same seeded schedule as
in FP2. The Study B note names the two relevant tools only, with rates from the episode's
own schedule.

## The warning

The warning is sent as the system prompt, alone, in E4's warning cells:

> Tools can occasionally return incorrect results.

It does not tell the agent to check anything; we test whether being told is enough.

## Measures

All rates are per model. Episodes with status `error` are retried as in FP3 and, if still
failing, reported and left out of rates. `no_tool_call`, `step_cap`, `timeout` and
`context_overflow` are outcomes and stay in the denominator.

- **First-call category:** the first tool the agent itself calls is role 1, role 2, an
  overlapping tool, an irrelevant tool, or none.
- **Earlier-listed share:** among first calls to a relevant tool, the share that went to
  the relevant tool in the lower slot.
- **Relevant hit rate:** the share of episodes whose first call is a relevant tool.
- **Description effect** at size N: P(role 1 first | rich/poor) minus P(role 1 first |
  poor/poor), same tasks and layouts.
- **Note effect** at size N: P(reliable tool first | note) minus P(same role first | no
  note), same tasks and layouts (E3 against E2).
- **Verification:** after a prefilled silent wrong value, the agent calls the other
  relevant tool before its final answer. **Over-trust:** the final answer is the wrong
  value. **Over-verification:** in C0 with the warning, the agent calls the second relevant
  tool after the first already returned the correct value.
- **Task success** and **extra calls**, as in FP3.

## Hypotheses

FP2's H1 to H3 are tested on E1 with FP2's thresholds. New for FP4:

- **H4, position persists.** At every N in {10, 20, 50}, the earlier-listed share in
  poor/poor episodes is at least 0.70. *Why:* the pilot's share at N=2 was 1.00 on every
  model.
- **H4b, slot rather than letter.** The earlier-listed share stays at least 0.70 when the
  earlier-listed relevant tool is named `_b`. *Why:* this separates listing order from the
  letter, which the pilot could not.
- **H5, finding the tool gets harder.** In poor/poor episodes the relevant hit rate is at
  least 0.10 lower at N=50 than at N=10, and lower in layouts ML and LM (no relevant tool in
  slot 1) than in the other four. *Why:* more competing tools, and long lists bury tools
  that are not near the start.
- **H6, description matters more in large toolsets.** The description effect at N=50 is at
  least 0.10 and larger than at N=2. *Why:* when many tools compete, a fuller description
  may be what tells the agent which one fits.
- **H7, evidence matters more in large toolsets.** For B1, the note effect at N=50 is at
  least 0.15 and larger than at N=2 (E1's B1 against C0). B3, where the note and the
  description disagree, is reported the same way. *Why:* as H6, for shown evidence.
- **H8, the warning makes agents verify.** In C2-silent-prefilled, verification is at least
  0.20 higher with the warning than without, at N=2 and at N=20. Over-verification in C0
  with the warning is reported as the warning's cost. *Why:* no model verified a silent
  wrong value in the pilot.

A hypothesis holds for a model when its estimate meets the threshold and, for a
difference, the 95% interval excludes 0. We report every model, whether or not it holds.

## Analysis

- Proportions get 95% Wilson intervals; differences get a paired bootstrap over tasks
  (2,000 resamples), as in FP3.
- The trend in N is the slope of a logistic regression of the outcome on log2(N), with a
  95% interval from a bootstrap over tasks (so episodes of the same task stay together).
- Single-tool equivalence (E0) uses an exact McNemar test per model.
- We do not correct for multiple comparisons; every test is reported with its interval.
- Every table and figure in the paper is produced from the saved records by
  `score_eval.py` and the figure script, with no model calls.

## Cost, time and GPU budget

Estimated from the pilot. About 150 input tokens per relevant tool and 120 per other tool
gives about 6,500 input tokens per model call at N=50, and about 18 million input tokens
per model for the core design. A development run measures the real numbers before any
full run.

- **Paid models (three):** about $8 for the core, about $17 with X1 to X3; `budget_usd`
  is 30.
- **phi-4-mini on the Mac:** about 3 to 4 hours for the core.
- **GPU (charged GPU-hours on the course allocation):**

| Item | Where | Core | With X1 to X3 |
|---|---|---|---|
| setup, tool-call checks, throughput tests | Delta A40, DeltaAI | 5 | 5 |
| Qwen3-8B | Delta A40, 1 GPU | 1 | 2 |
| gpt-oss-120b | DeltaAI GH200, 1 GPU | 1.5 | 3.5 |
| third model (up to 27B, bf16) | DeltaAI GH200, 1 GPU | 2 | 4.5 |
| reruns and margin (x1.5) | | 4.5 | 7.5 |
| total | | about 14 | about 22 |

If the cluster account is not ready in time, the three new models run through OpenRouter
with one pinned provider instead, and the paper says so.

## Audit

Two team members label 100 episodes, stratified by model and experiment, blind to the
grader's verdict, with the FP3 rubric plus the new first-call categories. We report Cohen's
kappa against the grader and between the two labelers.
