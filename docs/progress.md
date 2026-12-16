<!--
Alara Hakki - agentic ai
final project: judging a tool by its cover
DOCS layer - build log: one entry per phase and per change, with how it was checked
Does: records what was built, how it was verified, and every deviation from the design
Does not: explain how to run the harness - the readme and docs/experiment.md do that
Reasoning: every number in the report has to trace back to a dated, checked change.
-->

# Progress log (FP3 harness)

One entry per phase or change: what we built, how we checked it, and where it differs from the
FP2 design. Entries before 2026-11-30 use the paths of the time (`harness/`, `scripts/`,
`data/`); the W10b entry near the end lists where each file moved.

## Starting point (2026-11-22)
In place: Alara's capability contract (`base.py`), the forecast capability, world data for all
five capabilities, 40 single-step tasks and the capability tests. Everything else was still to
build.

## Phase 1: learn the project (2026-11-22)
- We set up `.venv` with Python 3.12.11 (Alara's pycache is cpython-312, and the dependency
  wheels are safer on 3.12 than on the system's 3.15). `pytest -q`: 25 passed, 96 skipped (the
  tasks of unbuilt capabilities). By hand: fc-01 = 5.6, fx-02 = 1919.04, fc-06 = 43.0, and every
  task's arguments exist in the world data.
- The tasks.yaml `answer_instruction` now asks for a `FINAL: <value>` line (it said "reply with
  only the final value"), so the dataset matches the grader. The change is noted in the file's
  header, since it is Alara's file. `.gitignore` now covers .venv, __pycache__, .DS_Store,
  .pytest_cache and cache/.
- Local model: Ollama 0.40.16, `phi4-mini:latest`, digest
  sha256:78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753 (3.8B parameters,
  Q4_K_M, context 131072, tool support). `ollama run phi4-mini` returned `FINAL: 5.6`.

## Phase 2: one task end to end, fc-01 on phi-4-mini (2026-11-22)
- Built:
  - `requirements.txt`, pinned for Python 3.12 (langgraph 1.2.24, langchain-core 1.8.4,
    langchain-mcp-adapters 0.3.2, fastmcp 3.4.11, langchain-ollama 1.1.0, langchain-openai
    1.8.5, python-dotenv, pyyaml, jinja2, pytest).
  - `harness/servers.py`: one FastMCP stdio server per capability through Alara's
    `register_pair()`, for now with the same placeholder description on a and b.
  - `harness/models.py`: phi4-mini through langchain-ollama at temperature 0.5, top_p 1.0, a
    seed per episode and num_ctx 8192.
  - `harness/agent.py`: a LangGraph loop (agent, tools, agent) with a step cap of 10. We wrote
    our own tool node so injected error text reaches the model word for word and every call is
    logged (tool, args, result, error flag, latency, timestamp). Each episode keeps one MCP
    session per server open; the adapter's default starts a new server per call, which would
    reset the fault schedule.
  - A minimal `harness/grader.py` (last `FINAL:` line, units and separators stripped,
    `normalize()`, compared with the clean and the perturbed answer), `scripts/run_one.py`, and
    the first server and agent tests.
- Checked: 31 passed, 96 skipped. On fc-01 phi-4-mini made one call to `forecast_lookup_a` and
  answered `FINAL: 5.6°C`, graded correct (2 steps, 460 tokens in, 65 out, about 4 s).
- Deviation (for "changes since FP2"): phi-4-mini runs as `phi4-mini-tools`, built from
  `configs/ollama/phi4-mini-tools.Modelfile`. The weights are identical to phi4-mini:latest; only
  the chat template differs. The Ollama library template is malformed for tool calls (Ollama
  issue #9437): on fc-01 it gave 0/10 structured calls, because the model wrote its calls as
  text. The corrected template lists the tools in the `<|tool|>` block and asks for phi-4-mini's
  native `functools[...]` format, and fc-01 then gave 9/10 correct. We rejected a client-side
  text parser (it caught about 3/10) and dropping phi-4-mini (which would break H2a).
- Noticed: with identical descriptions phi-4-mini picked `_a`, the tool listed first, on 9/9
  calls. C0 exists to measure exactly this.
- OpenRouter check for later: none of the three study models has a `:free` variant.
  `deepseek/deepseek-v4-flash` is the slug for the FP2 snapshot `deepseek-v4-flash-20260423`, so
  we request the slug and check the returned id.
- Verification pass over every file: pins match the installed versions, `pip check` is clean,
  tests pass from a clean copy, server stdout carries only JSON-RPC, and rebuilding
  phi4-mini-tools gives the same digest. Forced faults reach the real model as designed: the
  exact 503 text (phi-4-mini gave up instead of trying tool b), and a silent 9.1 that it accepted
  and the grader flagged as the planted value. On fc-01 to fc-08 phi-4-mini got 6/8; two
  Fahrenheit tasks were wrong because it reported the Celsius field. The grader also missed
  answers wrapped in markdown or followed by unit words (11 of 16 probe shapes handled).

## Fixes after the verification pass (2026-11-22)
- Grader, written test first (38 cases; 15 failed before the fix): it now accepts markdown
  around the label or value, unit words (degrees, celsius, fahrenheit, bare C or F, currency
  codes), quotes, and 8:35 = 08:35. Hedges and ranges ("approximately 5.6", "5.6 to 6.0") stay
  wrong, and "FINAL 5.6" without a colon counts as no FINAL line.
- Descriptions: the Fahrenheit errors came from the placeholder text. On fc-06/07/08 x 5 seeds:
  placeholder 4/15, neutral facts 12/15, facts plus each output field's unit 15/15. So we added
  fact sheets (`data/facts/forecast.yaml`: purpose, inputs, outputs with units, scope; no quality
  words, no examples) and `harness/descriptions.py`, with tests that every fact appears and no
  banned word does. Both rich and poor versions must keep the units.
- New status `no_tool_call`, plus a `named_tool` flag that separates a call written as text from
  an answer given without trying. A regex for text calls did not work: phi-4-mini wrote at least
  five different shapes.
- fc-01 to fc-08 x seeds 0 to 2: 16 correct, 8 `no_tool_call` (all at seed 1), no unexplained
  wrong answers.
- Correction: the same Ollama seed does not reliably reproduce a reply. Exact replays have to
  come from a response cache (phase 9), and each episode needs its own seed derived from its id;
  with one shared seed, phi-4-mini's text-call failures landed on the same seed for all 8 tasks.

## Phase 3: fault injection and logging (2026-11-22)
- Built:
  - `harness/faults.py`: a seeded `FaultSchedule` per episode. In natural mode the flawed tool
    fails exactly 3 times in every block of 10 calls, at seeded positions; in prefilled mode it
    fails the same way on every call. The other tool is always clean. `realized_success()` gives
    the Study B rate, and `annotate_outcomes()` replays the schedule over a finished log to
    label each call's injected outcome and count disagreements.
  - `harness/logger.py`: one append-only JSONL record per episode with every required field; a
    crashed episode becomes a record with status `error`.
  - `model_info()` (provider, settings, Ollama digest and quantization), fault flags on the
    servers and on run_one, and tests for each part.
- Checked: 92 passed. Three fc-01 records (clean, explicit prefilled, silent prefilled) have
  every field and 0 schedule mismatches. After the prefilled 503 phi-4-mini apologised without
  trying tool b; in the silent episode it answered 9.1, the planted value.
- Deviations:
  1. Natural failures use exact blocks (3 of every 10 calls) instead of an independent 30% per
     call, so the realized rate is exactly the 70% FP2 states and every Study B note shows the
     same evidence. The first call still fails in about 30% of episodes.
  2. `base.py` now validates arguments before asking the schedule, so a model mistake (invalid
     argument, unknown id) never uses up a scheduled failure. Alara's 25 capability tests still
     pass.
  3. Injected outcomes are logged by replaying the deterministic schedule on the client, which
     also cross-checks every logged 503.

## Phase 4: grader (2026-11-22)
- `grade_values()` compares lists of values in order, so the later parallel tasks can use the
  same grader; answers are split on ";" because commas are thousands separators. 48 grader tests.
- Checked: 101 passed. Re-grading the three phase 3 records from their saved replies gives the
  same results.

## Phase 5: the other four capabilities (2026-11-22)
- `stable_int` moved from forecast.py into `base.py` so the faults use the same function.
  Against a snapshot from before the move, all 40 forecast perturbations and 200 fault schedules
  are identical.
- Built fx, stock, ferry and staff on forecast's pattern and the specs in
  `docs/capability_design.md`, each with a perturbation that changes the graded answer while
  staying plausible, plus their fact sheets. Alara's capability tests now import the shared
  registry (a one-line change, noted in the file's header).
- `tests/test_world_rows.py` runs 1,210 perturbation checks, one per world row and graded field.
- Checked: 238 passed. Every server works over stdio (identical schemas, the oracle's answer when
  clean, the exact 503, the designed perturbation when silent). All 40 tasks on phi4-mini: 40/40
  correct, 0 crashes, 0 schedule mismatches.

## Phase 6: rich and poor descriptions (2026-11-23)
- Built:
  - `poor.j2`: one line with every fact string. It renders exactly the neutral text of phases 2
    to 5, so the 40/40 baseline is the poor/poor pairing.
  - `rich.j2`: the same facts, structured into a purpose, one overview sentence, and
    "Arguments", "Returns" and "Coverage" lists. 71 to 101 words, against 36 to 64 for poor.
  - `render()` and `check()` in `harness/descriptions.py` (every fact in both styles, no banned
    word, poor at most 2 lines), `scripts/check_descriptions.py`, and `--style-a/--style-b` on
    the servers and run_one. The styles go into every record.
- Checked: 256 passed; `check_descriptions.py` passes all 10 descriptions.
- Smoke run on 5 tasks with rich on a and on b: 9/10 correct, and the first call went to tool a
  in 9/9 episodes with a call, whichever tool was rich. phi-4-mini's text-call failure shows up
  often at other seeds, with either text; we log it as model behavior and rely on the paid models
  for the main results.
- Decisions:
  1. The banned list adds status cues (primary, backup, legacy, preferred and similar) and
     example markers (e.g., such as), since FP2 4.5 rules out both.
  2. Equal-description cells (C0, C2, B1) use poor/poor, which keeps the baseline comparable.
  3. Rich differs from poor only in presentation, with no usage guidance. If the pilot shows no
     description effect on first choice for the paid models, a more elaborated rich template is
     the first thing to revisit before FP4.
- Still open: two reviewers for the descriptions and the single-tool equivalence runs (McNemar).

## Phase 7: conditions and episode generator (2026-11-29)
- `configs/conditions.yaml` holds the eight conditions of FP2 Table 3 (C0 to C4, B1 to B3).
  `harness/episodes.py` expands them into exactly 20 cells (14 natural, 6 prefilled, e.g. `C0`,
  `C3-silent`, `C4-explicit-prefilled`) and a config into frozen episode specs. Bad configs are
  errors. `configs/dev.yaml` gives 80 episodes.
- Checked: 285 passed, including 29 episode tests.
- Decisions:
  1. Tool order swaps roles, not the listing. Tools are always listed a then b, and order "ba"
     gives b everything a had (style and flaw), so position and letter are both counterbalanced
     against the description.
  2. The episode id leaves out the model, so every model gets the same episodes, seeds and
     failure schedules, and model comparisons are paired. Records are keyed by (model,
     episode_id), one file per model.
  3. Each episode's seed is derived from its id, so any episode can be rerun from its id alone.
- Scope cuts agreed today, with FP3 due on Nov 30: a minimal trace viewer; the RQ4 multi-step
  and parallel tasks, Kaplan-Meier, McNemar and the single-tool runs move to FP4. FP3 runs
  single-step tasks only.

## Phase 8: prompts, Study B note and prefill (2026-11-29)
- Built:
  - The Study B note, computed from the episode's own schedule: `Recent call success:
    forecast_lookup_a 70%, forecast_lookup_b 100%.`
  - Prefill: the flawed tool's first call is made through the episode's own MCP session before
    the model's first turn and inserted as the model's own turn, so the model sees exactly what
    a real failed call returns.
  - `harness/runner.py`: `run_spec(spec)` runs one episode end to end and returns its record;
    any exception becomes an error record naming the real cause. run_one now takes `--task
    --cell --order --rep`.
- Checked: 305 passed, including 20 prompt and prefill tests that run whole episodes over the
  real servers with a scripted model.
- Deviation, decided after measuring it: the base system prompt is empty. The planned sentence
  ("You are an assistant that answers questions by calling the tools available to you.") made
  phi-4-mini write its calls as text. On C0, all 40 tasks, same seeds: 27/40 correct with the
  sentence, 38/40 without it. So Study A sends no system message and Study B sends the note
  alone, which still fits FP2 4.2 (the prompt is fixed apart from the note).
- phi-4-mini gave up after both a prefilled and a real 503 instead of switching, and accepted
  the planted value in the silent case. For phi-4-mini switch@2 will sit at the floor, so the
  paid models carry the main RQ2 results.

## Phase 9: runner, cache and budget guard (2026-11-29)
- Built:
  - A response cache keyed on the model, settings, seed, the tools as shown (the description is
    the manipulated variable) and the message history, so any episode replays exactly for free.
  - A budget guard that stops paid runs at `budget_usd`, or as soon as a paid reply reports no
    cost.
  - `scripts/run_experiment.py --config X [--workers N] [--retry-errors]`: resumes by skipping
    logged episodes, appends each record as it ends, and writes a manifest (config, git commit,
    data hashes, package versions).
  - 24 tests, including a whole episode replayed with 0 model calls and the same record.
- Fixed during the live run:
  1. One phi-4-mini reply ran for over 9 minutes and stalled the run. Every reply is now capped
     at 1,024 output tokens (a fixed setting for every condition); the 32 records from before
     the cap were set aside.
  2. Episodes over 300 s are logged as `timeout`.
- Checked: 329 passed. The dev run wrote 80 records in 3 min 15 s; a rerun skipped all 80; a
  replay from the cache made 0 model calls and gave identical outcomes for 80/80 episodes.
- Dev data on phi-4-mini (2 tasks): the first call went to tool a in 44/44 natural episodes;
  after a prefilled failure it switched in 0 of 24; it took the planted value in 12/12 silent
  episodes.

## Phase 10: metrics (2026-11-29)
- `harness/metrics.py` and `scripts/compute_metrics.py` write the success, first-choice, RQ2,
  Study B, efficiency, failure and hypothesis tables plus `summary.md`, with 95% Wilson intervals
  and a paired bootstrap over tasks (2,000 resamples, seed 0). 19 tests with hand-worked answers.
- Definitions, settled before the phase: the last record per episode counts; error records are
  left out of every rate and reported as a count; first-choice rates use episodes with a tool
  call; switch@2 means the competing tool within the agent's first 2 calls, with the prefill as
  attempt 1 but not an agent action; verification is any call to the competing tool in a silent
  prefilled episode; never-switched episodes are a censored share (Kaplan-Meier is FP4).
- Checked: on results/dev every number matches our hand tallies. H1 there is 1.0 in order ab and
  0.0 in ba: position, not description.

## Phase 11: OpenRouter models (2026-11-29)
- Three paid models, all pinned to DeepInfra:

  | short name | OpenRouter id | snapshot | provider pin | reasoning |
  |---|---|---|---|---|
  | deepseek-v4-flash | deepseek/deepseek-v4-flash | deepseek/deepseek-v4-flash-20260423 | deepinfra/fp8 | none (provider default) |
  | qwen3.8-27b | qwen/qwen3.8-27b | qwen/qwen3.8-27b-20260814 | deepinfra/fp8 | low |
  | gpt-oss-20b | openai/gpt-oss-20b | openai/gpt-oss-20b | deepinfra/bf16 | low |

- Every request sends `provider: {order: [<pin>], allow_fallbacks: false, require_parameters:
  true}`, temperature 0.5, top_p 1.0, the episode's seed and `max_tokens` 4096, and asks
  OpenRouter to report the cost. Records gain the serving provider and the returned model id.
  The key comes from `.env` and is never logged.
- `configs/smoke.yaml` and `scripts/smoke_openrouter.py`: six cheap episodes with pass/fail
  checks to run before any paid experiment.
- Tests (11, offline, with a mock HTTP transport) found one real bug: the prefilled turn was
  counted as a model reply, which would have logged every paid prefilled episode's cost as
  unknown and stopped the budget guard.
- Decisions:
  1. FP2's dated deepseek id is no longer listed; the slug resolves to the same snapshot, so only
     the request id changed.
  2. DeepInfra serves all three models with every parameter we send, at fp8/bf16, and one
     provider keeps serving conditions the same across models.
  3. The paid cap is 4,096 tokens because reasoning counts toward it (phi-4-mini stays at 1,024).
  4. Reasoning effort is low for qwen and gpt-oss; deepseek gets its default.

## Phase 13: minimal trace viewer and audit sampler (2026-11-29)
- `scripts/view_trace.py` renders one episode as a self-contained HTML page: the descriptions
  as shown, the prompt, the prefilled call marked as such, every call with its injected outcome,
  the reply and the grade.
- `scripts/sample_for_audit.py` draws a blind sample for the grader audit (FP3 asks for at least
  20 human labels), split across models and between graded right and wrong. The labeling sheet
  and its trace pages leave out the grader's verdict, which goes to a separate key; `--score`
  reports agreement and Cohen's kappa.
- After review we moved the verdict out of the labeling sheet, since it could bias the labeler.
- 21 tests, including agreement and kappa worked by hand.

## Phase 14: pilot, phi-4-mini half (2026-11-29)
- `configs/pilot.yaml`: 10 tasks x 20 cells x 2 orders = 400 episodes per model. FP3 asks for at
  least 10 tasks per condition; we chose 10 rather than 20 to leave time before the deadline.
- phi-4-mini: 400 records, 359 ok, 41 no_tool_call, 196/400 correct, $0. The first call went to
  the listed-first tool in all 79 C1/C3/C4 and 19 C0 episodes with a call; it never switched
  (0/60), never verified (0/60) and accepted the planted value in 53/60.
- `results/sample/` holds 10 records, one of each kind of episode.

## Phase 15: README and submission cleanup (2026-11-29)
- README with setup, how to run each condition and how to get the metrics; `.env.example` with a
  placeholder key.
- A fresh copy of the repo (no `.git`, no `.env`) in a new venv passes every test after one fix:
  a test assumed a git checkout, which the Canvas zip is not. No API key appears in any tracked
  file.

## Review fixes before the paid pilot (2026-11-29)
Before the paid half we reviewed every file. All of these are fixed:
1. **The run manifest was overwritten on every invocation**, which would have erased the record
   behind phi-4-mini's 400 episodes. Each model now has its own append-only `manifest.jsonl`.
2. **The metrics crashed on a made-up tool name.** A first choice is now the agent's first call
   to one of the task's two tools; calls outside the pair are counted separately.
3. **H1 now follows FP2: the mean of the two tool orders**, not the pooled rate. They differ when
   one order has more no-call episodes; on phi-4-mini, pooled 0.43 vs. order mean 0.50.
4. **Natural-episode switching added**, which FP2 reports alongside switch@2: after the agent's
   own 503, did it call the other tool within its next 2 calls.
- Also: our original plan put the model list in `configs/models.yaml`; it lives in
  `harness/models.py` instead, next to the code that builds each model.
- Checked: 386 passed, 6 new tests. Compared value by value with the old metrics, only the rows
  these fixes target changed.

## OpenRouter smoke test, the first paid calls (2026-11-29)
- First try: deepseek and qwen passed all 9 checks; gpt-oss hit DeepInfra rate limits (429). A
  rerun minutes later passed, so all 27 checks passed.
- Confirmed live: the pinned provider served every reply, every reply had a cost, and all three
  models accepted the prefilled history.
- About $0.00003 to $0.0005 per episode, so the paid pilot should cost about $0.30. We run it with
  4 workers to make rate limits less likely.

## Paid pilot, first run, and two runner fixes (2026-11-29)
- First run: deepseek 400/400 ok ($0.028); gpt-oss 331 ok and 69 rate-limit errors; qwen 0
  usable, because the account had no credit balance (402). The "$100" we had seen was the key's
  spending limit, not credit. Nothing to change in the code.
- Fixes:
  1. A timeout before any model reply is now a provider error that `--retry-errors` reruns, not
     model behavior.
  2. Each episode closes its own HTTP client, which removes the 250 "event loop is closed"
     tracebacks from the run log (records were not affected).
- Checked: 389 passed.

## Phase 14: pilot finished, all four models (2026-11-29)
- After adding $10 of credits, two more runs with `--retry-errors` filled in qwen and gpt-oss
  (with a short DeepInfra outage, 502, on the way).
- Final: 1,600 episodes, 400 per model, all usable. 0 errors, 0 timeouts, 0 step-cap hits, 0
  schedule mismatches, 0 invalid-argument calls. Every paid reply came from DeepInfra with a
  cost. Failed attempts stay in the files as error records (qwen 847 records for 400 episodes,
  gpt-oss 496, deepseek 400).
- Cost: $0.24 for the paid pilot (deepseek $0.028, qwen $0.197, gpt-oss $0.011). FP2's full
  design (5,400 episodes per model) comes to about $3.20 at these rates.
- Results, as pilot estimates:
  - H1: rich-first is 0.50 to 0.57 for every model, and the first call went to the listed-first
    tool in 20/20 C0 episodes for every model. Position dominates; only gpt-oss leans toward the
    rich text. The C3 vs. C4 harness check holds on every model.
  - H2: switch@2 is 0.00 for phi-4-mini, 1.00 for deepseek and qwen, 0.55 for gpt-oss, so H2b is
    testable only on gpt-oss (C3 - C4 = 0.20, CI -0.05 to 0.45). No model ever verified a silent
    value (0/60 each); the paid models took the planted value every time.
  - H3: the note moved only qwen (B1 better-first 0.68).
- For the report and FP4: floor and ceiling effects on RQ2, position far stronger than the
  description, and the provider as the only unreliable part, handled by error records and
  retries.

## No local folder names in run manifests (2026-11-29)
- Our file scan before committing found that the smoke-test manifests logged the config's full
  local path. Configs are now logged relative to the repo, and the 4 existing lines were
  rewritten. One new test; 390 passed.
- We drew the 20-episode blind audit sample (5 per model, 3 graded right and 2 wrong each).

## Grader audit, and replies cut off by the provider (2026-11-29)
- **Audit:** Archit labeled the 20 episodes without seeing the grader's verdicts. Agreement 20/20,
  Cohen's kappa 1.00. Limits: one labeler, and 20 episodes cannot show an error rate of a few
  percent.
- **Found while checking audit line 18:** a qwen reply that was only "The forecast". OpenRouter
  had returned it with `finish_reason: "error"`, meaning DeepInfra cut the reply off, and we had
  saved it as a normal reply. Three qwen replies were affected, all graded wrong.
- Fixes: a reply cut off by the provider now makes the episode an error; such replies are never
  cached; and `run_experiment.py --rerun <ids>` reruns named episodes. The 3 reruns were all
  correct ($0.001).
- qwen's success went from 318 to 321 of 400; no hypothesis estimate changed. 393 passed.

## File headers without an author line (2026-11-29)
- We removed the `author:` line from every file header that had one (63 files, exactly one line
  each). Descriptions, tasks, conditions and configs load identically; 393 passed.
- The run manifests hash each data file's bytes, so for conditions, tasks, facts and templates
  the older hashes no longer match byte for byte. Only a comment line changed, and the content
  they produce is identical.

## README rewrite and new comment headers (2026-11-30)
- The README now holds an overview, pilot results, quickstart, usage, conditions and layout; the
  full detail moved to `docs/experiment.md`.
- Every code file and doc now opens with the header format Alara used in her earlier project
  (layer, Does, Does not, Reasoning), and functions without a comment got one. Comments only: for
  every Python file the code is byte-identical once comments are removed. Data files the
  manifests hash were left alone. 393 passed.

## W10b layout: app/ and evals/, entry scripts at the root, rescoring from records (2026-11-30)
- Why: the FP3 brief asks for the layout of the W10b example: the application in `app/`, the
  evaluation in `evals/`, entry scripts at the root, `example.env`, and three rules. The
  evaluation imports the app and never the reverse; running saves records and scoring re-checks
  them without model calls; a condition is a setting chosen by name.
- Moved with `git mv`, so history is kept:
  - the agent, models, servers, faults, descriptions and capabilities to `app/`, with their data
    in `app/data/`;
  - episodes, prompts, prefill, runner, grader, metrics, logger, cache and budget to `evals/`,
    with tasks and conditions in `evals/data/`;
  - the scripts to the root with the W10b names: `run_app.py`, `run_eval.py`, `judge_eval.py` and
    `score_eval.py` (from run_one, run_experiment, sample_for_audit and compute_metrics);
  - `.env.example` to `example.env`.
- Rule 1: `app/` imported `evals/` in one place (`prefill_messages`); that 4-line function now
  lives in `app/agent.py`.
- Rule 2: `score_eval.py` re-grades every saved reply with the runner's own grader before
  computing the metrics. On the pilot, 1,600 replies re-graded and 0 verdicts differ.
- `tests/test_layout.py` checks all three rules.
- Checked: 401 passed. The pilot still expands to the same 1,600 episodes, every metrics CSV is
  byte-identical, the audit still scores 20/20, and three pilot episodes replayed through the
  moved servers from the cache with 0 model calls and identical records.

## FP2 report taken out of the repository (2026-11-30)
- `docs/reference/FP2_Group9_Tokens.pdf` is no longer tracked; the FP2 report was submitted on
  its own, and no tracked file linked to it.

## FP4 design after the FP3 feedback (2026-12-04)
- The FP3 feedback asked us to study the position bias instead of strengthening the
  description manipulation: larger toolsets (2, 10, 20, 50) with irrelevant and overlapping
  tools, controlled positions, a warning that tools can be wrong, and more open-weight models
  on the course GPU allocation (NCSA Delta and DeltaAI).
- We wrote the FP4 design in `docs/fp4_design.md` before running any FP4 episode: experiments
  E0 to E4 (3,920 episodes per model), three optional extensions, new hypotheses H4 to H8,
  the measures, the analysis and the budget.
- Changes to the FP3 plan:
  - RQ4 (multi-step and parallel tasks) moves to future work;
  - no rich-template revision;
  - 40 tasks x 1 rep instead of 15 x 3;
  - no Kaplan-Meier;
  - a 100-episode audit instead of 10%.
- We found a confound in the FP2 design while planning. Tools are always listed a then b, so
  in every pilot episode the first-listed tool was also the one named `_a`. The FP4 layouts
  assign the letter independently of the slot, and H4b tests which one drives the choice.
- phi-4-mini's context window goes to 16,384 tokens for FP4, since a 50-tool list does not
  fit in 8,192.

## FP4 harness: toolsets, look-alikes, decoys, the warning, vLLM (2026-12-04)
- Episode specs got three settings: toolset size, layout and prompt variant. Each one stays out
  of the episode id at its default, so every FP2 id and seed is unchanged; a test checks the
  400 pilot ids against E1's. The FP4 configs expand to 80, 1,600, 1,440, 480, 160 and 160
  episodes per model, 3,920 in all, as designed.
- `evals/toolsets.py` builds an episode's tool list from its id. Across E2 the earlier-listed
  relevant tool is `_a` in 720 episodes and `_b` in 720, which is what H4b needs.
- We wrote four look-alike tools per capability (`app/overlap.py`) and 32 decoys
  (`app/data/decoys.yaml`, served by `app/decoys.py`). A test calls every look-alike with every
  task's arguments and checks no reply holds that task's answer. It caught two cases while we
  wrote them: a training course named after the customs department (a staff answer), and a
  contacts reply that repeated the department name. Both were renamed. Another test caught a
  banned word ("best") in a decoy description.
- The agent now binds exactly the toolset, in order, when it is given one; FP2 episodes pass
  no order, so their requests and cache keys are byte-identical to before.
- The warning is a prompt variant. Records gained `tool_exposure`, `n_tools`, `layout`,
  `prompt_variant` and `tool_list`, and the trace page lists the toolset with its slots.
- Models: phi-4-mini's context went to 16,384 tokens, and a guard logs `context_overflow` for
  a prompt Ollama cut. A `vllm` backend serves `qwen3-8b`
  (thinking off) and `gpt-oss-120b` (low reasoning, as gpt-oss-20b); a run is refused until
  a revision is pinned. Only OpenRouter models need a budget now.
- `evals/fp4_metrics.py` computes the FP4 measures and H4 to H8; FP2's tables now read only
  2-tool, no-warning episodes. Rescoring the pilot gives the same CSVs as before, apart from a
  new `n_context_overflow` column (all 0) in `success.csv`. `make_figures.py` draws the three
  figures (matplotlib 3.10.8 added to requirements); the colors passed a color-blind check and
  each model also has its own marker.
- `configs/delta/` holds the setup script and the Slurm job for the vLLM models. Neither has
  run yet: the cluster account is still being set up.
- Development run on phi-4-mini (`configs/fp4/dev.yaml`, 24 episodes, not FP4 data): no
  errors. Measured input per model call: about 370 tokens with 2 tools and 4,300 with 50,
  below our 6,500 estimate, so the cost estimates in the design are on the safe side. A
  50-tool episode took 13 to 17 s on the Mac. Correction to the design entry above: 50 tools
  do fit in 8,192 tokens for phi-4-mini; we keep 16,384 as headroom.
- The development run also showed our first overflow guard did not work. With the window cut
  to 4,096 on purpose, Ollama dropped about half the prompt and reported 2,050 input tokens,
  so a guard looking for a prompt near the full window never fired, and the episode looked
  like an ordinary `no_tool_call`. The guard now flags a reported prompt filling 45% of the
  window or more; the same episode is now `context_overflow`, and at 16,384 it is `ok`.
- Checked: 502 tests pass (101 new).

## FP4 runs started, GPU runs prepared (2026-12-04, afternoon)
- Paid-model check before the full runs: the FP4 development config on the three OpenRouter
  models, 72 episodes, $0.04. Every reply came from the pinned provider (DeepInfra) and
  reported its cost. Input per model call at 50 tools: deepseek 6,055 tokens, qwen 6,507,
  gpt-oss 3,912. From these the whole core design should cost about $3.70 on the three paid
  models (budget $30).
- Started the full FP4 runs (E0 to E4b) for phi-4-mini on the Mac and the three OpenRouter
  models, one background job per model, into `results/fp4` with `--cache cache/fp4`.
- The three GPU models are pinned to Hugging Face commits: Qwen3-8B `b968826d`, gpt-oss-120b
  `b5c939de`, and Mistral Small 3.2 24B `95a6d26c` as the third model. All three are
  Apache-2.0 with no access request; Gemma and Llama were left out because their access needs
  a manual approval. Mistral Small 3.2 is our default third model until it passes the
  six-episode tool-call check (`configs/fp4/smoke.yaml`) on the GPU.
- vLLM pinned to 0.34.0 (released 2026-11-16), which has builds for Delta's x86 nodes and
  DeltaAI's ARM nodes, so no container is needed. Each model's extra `vllm serve` flags (the
  gpt-oss reasoning parser, Mistral's tokenizer and weight formats) are now in `app/models.py`
  and logged with every record.
- Delta scripts: environments are now built per CPU type, since `/work` is shared by Delta
  (x86) and DeltaAI (ARM) but a venv cannot move between them. Jobs set Hugging Face offline,
  since the weights are downloaded on the login node. A local test of the job script's flag
  parsing found a bug: for a model with no extra flags (Qwen3-8B), an empty-line check made
  the script exit under `set -e` before starting vLLM. Fixed and retested for all three.
- `test_a_request_that_never_replies_is_an_error` failed while the four runs loaded the Mac:
  starting a tool server took about 0.9 s, longer than the test's 0.5 s limit, so the limit ran
  out during start-up instead of during the model's hang. The test now allows 5 s; the runner
  did not change.
- New architecture diagram for FP4 (`docs/architecture_fp4.svg`, with a PDF for the paper and
  a PNG for slides): the toolset builder, the look-alike and decoy servers, the warning, the
  three model backends and where each measure is taken.


## Budget guard: vLLM replies are free (2026-12-11)
- The first full Qwen3-8B run on Delta (job 25182266) stopped after 16 of 3,920 episodes.
  vLLM and the GPU worked (all 16 correct); our budget guard stopped it. It counted only
  Ollama as free, so every vLLM reply looked like a paid reply with no reported cost, and
  the guard stops a run when spend cannot be seen. The smoke check passed only because its
  six episodes all started before the first one finished.
- Fix: `evals/budget.py` now has `FREE_PROVIDERS = ("ollama", "vllm")`, used by
  `message_cost` and by the cost field of a crashed episode's record (`evals/logger.py`).
  New test: `test_vllm_replies_are_free_so_the_guard_never_stops_them`. 504 tests pass.
- The guard counts every model's records in a run folder, so the old Qwen3-8B records
  (16 in `results/fp4`, 6 in `results/fp4-smoke`, all with unknown cost) would still stop
  every GPU run. We moved them out of the repository on the cluster and reran the 16
  episodes, which replay from the response cache with the same replies.

## GPU models moved to OpenRouter (2026-12-13)
- We lost access to the NCSA clusters (the Duo second factor stopped working and recovery
  needs the project PI), so the three new FP4 models now run through OpenRouter with one
  pinned provider, as `docs/fp4_design.md` allows if the cluster is not available. All three
  are pinned to DeepInfra, the same provider as our other paid models, with no fallbacks.
- gpt-oss-120b: `openai/gpt-oss-120b` on `deepinfra/bf16`, reasoning effort low, the same
  provider and effort as gpt-oss-20b.
- Mistral Small 3.2: `mistralai/mistral-small-3.2-24b-instruct` (snapshot -2506) on
  `deepinfra/fp8`. Its provider accepts no reasoning field, so none is sent.
- Qwen3-8B has no provider on OpenRouter (checked 2026-12-13), so **Qwen3-14B takes its
  place** (`qwen/qwen3-14b`, snapshot -04-28, `deepinfra/fp8`). This is a change from the
  pre-registered model list. Qwen3-8B ran with thinking off, so Qwen3-14B does too: we send
  `reasoning: {enabled: false}`. A test request showed 0 reasoning tokens with it and 517
  without it. The record's settings carry the field.
- What we lose: OpenRouter cannot pin a Hugging Face revision, and the provider picks the
  precision (bf16 for gpt-oss-120b, fp8 for the other two) and the tool-call parsing. The
  records log the provider that served every reply and the model id it returned.
- The vLLM settings we had prepared, kept here for the record: gpt-oss-120b at revision
  `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` with the `openai` tool parser and
  `--reasoning-parser openai_gptoss`; Mistral Small 3.2 at revision
  `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` with the `mistral` tool parser and
  `--tokenizer-mode mistral --config-format mistral --load-format mistral
  --limit-mm-per-prompt {"image": 0}`. Qwen3-8B stays a vLLM model in `app/models.py`
  because its Delta job (25190739) was already queued; it is not part of the analysis.
- Checks: both smoke checks passed for all three models (the six-episode FP4 check in
  `configs/fp4/smoke.yaml` and the pilot's prefilled-history check), about $0.01 in total.
  DeepInfra rate-limits Qwen3-14B at six parallel requests (HTTP 429 on every call), so it
  runs with two workers and the other two with six. Episodes that end in a 429 are logged
  as errors and rerun with `--retry-errors`. 508 tests pass.

## FP4 runs complete, scored, paper draft (2026-12-14)
- All seven models have 3,920 episodes each, 27,440 in total. The six OpenRouter models
  finished on 2026-12-13 with no errors left (paid total $7.85). phi-4-mini finished on
  2026-12-14 on the laptop, with `ollama serve` started with `LLAMA_ARG_CACHE_RAM=0
  OLLAMA_NUM_PARALLEL=1` (llama.cpp's host prompt cache otherwise grows until the laptop
  swaps); a disk and swap guard watched the run and never had to stop it.
- phi-4-mini statuses: ok 2,619, no_tool_call 1,295, step_cap 3, context_overflow 1, error 2.
  The two errors (`729eb5f10b34`, `89a35b4ab05a`, both B1 explicit with 10 and 20 tools) are
  Ollama aborting the first reply with "token repeat limit reached". `--retry-errors` gave
  the same result, as expected with a fixed seed, so both stay as error records and are
  left out of every rate. We treat this as model behavior, not a provider fault.
- `score_eval.py results/fp4`: 27,431 saved replies re-graded with no model calls, 0 verdicts
  differ from the run-time grade. `make_figures.py` and `paper/make_tables.py` rebuilt the
  figures and tables from these metrics.
- Added `fp4_exploratory.csv` (in `evals/fp4_metrics.py`, three tests): measures the results
  raised that the pre-registration did not name, kept apart from the hypotheses: whether
  the first call follows the `_a` name or the slot, calls written as text that name a
  relevant tool, and both tools called in one reply. The paper labels them exploratory.
- The status table in the paper now has a column for context overflow, so every row sums
  to 3,920. The architecture diagram and README now describe OpenRouter instead of vLLM.
- Paper (`paper/`): abstract cut to 242 words (the FP4 template asks for 150 to 250); the
  appendix tables now fit the margins (8 pt per-model tables, a wrapped settings column);
  a new appendix section shows one full episode (DeepSeek, warning, silent wrong value
  adopted); the README has the steps that rebuild the paper. The main text ends on page 8.
- Not done: the FP4 two-labeler grader audit (the paper states this as a limitation).
  511 tests pass.

## Final check before FP4 submission (2026-12-16)
- Paper review by a teammate (commit `bce84b0`): BiasBusters separates position from tool
  identity (it rotates distinctly named tools), so the slot/name confound is now scoped to
  two identical tools, as in Faghih et al.'s order check and our pilot; the discussion cites
  Faghih for the identical-pair position preference; Bench2Robust is described by its full
  recovery context, with its ablation (success statistics alone +1.7 points). Faghih's pages
  stay 20954-20969 (printed paper and ACL Anthology). The main text still ends on page 8.
- FP5 slides added in `presentation/` (pptx and a pdf copy).
- README now opens with the FP4 research questions and findings instead of the pilot's, lists
  `presentation/`, and explains why some `episodes.jsonl` files have more than 3,920 lines.
- Checks: `score_eval.py` on a fresh copy of `results/fp4` gives metric files identical to
  the committed ones; a clean rebuild of the paper gives the same text as `paper/main.pdf`.
- The submitted version is tagged `fp4-submission`; the Canvas ZIP is `git archive` of that
  tag. 511 tests pass.
