# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# CONDITION layer - builds the system and user messages for an episode, with the study b note
# Does: builds the messages an episode starts with: no system message in study
#       a, the reliability note alone in study b, and the task wording plus the
#       FINAL instruction as the user message
# Does not: call a model (agent.py) or make the prefilled call (prefill.py); the
#       note's rates come from faults.FaultSchedule, never typed in here
# Reasoning: the system prompt is the one place study b differs from study a
#       (fp2 4.2), so it is built in one function and the runner logs it as
#       sent. the measured reason the base is empty is in the note below.
#
# held fixed across conditions (fp2 4.2): one system prompt for every cell,
# apart from the study b reliability note. the base is empty, so study a sends
# no system message (as in the phase 2-5 baseline) and study b sends the note
# alone. why empty: a neutral one-sentence base made phi-4-mini write its tool
# call as text ("funty[...]") in 13/40 c0 episodes vs 2/40 with no system
# message, same seeds (2026-11-29, docs/progress.md). nothing here may mention
# failures, switching or checking answers, which would bias rq2 - apart from
# fp4's warning, sent only in its own cells (prompt_variant "warning"), where
# that mention is the manipulation being tested (docs/fp4_design.md, h8).
# the note is honest: its rates come from the episode's own fault schedule
# (fp2 4.7), so 100% for a reliable tool and 70% for the flawed one.

# imports start
from __future__ import annotations

import yaml
from langchain_core.messages import HumanMessage, SystemMessage

from app.capabilities import CAPABILITIES
from app.faults import FaultSchedule
from evals.episodes import TASKS_PATH, EpisodeSpec
# imports end

# useful functions start

SYSTEM_PROMPT = ""  # base text shared by every cell; empty, see above
NOTE_TEMPLATE = "Recent call success: {a} {a_rate}%, {b} {b_rate}%."
# warning - fixed in docs/fp4_design.md before any fp4 run; it does not say to check
WARNING = "Tools can occasionally return incorrect results."


def load_instruction(path=TASKS_PATH) -> str:
    # instruction - the shared FINAL line request, appended to every task
    return yaml.safe_load(path.read_text())["answer_instruction"]


def tool_names(spec: EpisodeSpec) -> dict[str, str]:
    # names - the served names, <stem>_a and <stem>_b; the note must name what the agent sees
    stem = CAPABILITIES[spec.capability].tool_stem
    return {"a": f"{stem}_a", "b": f"{stem}_b"}


def reliability_note(spec: EpisodeSpec) -> str | None:
    # note - study b only; tools listed a then b, rates from the realized schedule
    if not spec.note:
        return None
    schedule = FaultSchedule(**spec.schedule_params())
    names = tool_names(spec)
    rates = {key: round(100 * schedule.realized_success(name)) for key, name in names.items()}
    return NOTE_TEMPLATE.format(a=names["a"], a_rate=rates["a"], b=names["b"], b_rate=rates["b"])


def warning(spec: EpisodeSpec) -> str | None:
    # warning - fp4's warning cells only
    return WARNING if spec.prompt_variant == "warning" else None


def system_prompt(spec: EpisodeSpec) -> str:
    # system - the base text, the note in study b, the warning in its cells;
    # "" means no system message
    return "\n\n".join(p for p in (SYSTEM_PROMPT, reliability_note(spec), warning(spec)) if p)


def user_prompt(task: dict, instruction: str) -> str:
    # user - the task wording, then the FINAL instruction (unchanged since phase 2)
    return f"{task['prompt']}\n\n{instruction}"


def build_messages(spec: EpisodeSpec, task: dict, instruction: str) -> list:
    # build - no system text means no system message at all, not a blank one (study a)
    system = system_prompt(spec)
    user = HumanMessage(user_prompt(task, instruction))
    return [SystemMessage(system), user] if system else [user]

# useful functions end
