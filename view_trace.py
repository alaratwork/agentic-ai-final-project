# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - renders one logged episode as a static html timeline for reading and auditing
# Does: turns one episode record into one html page: the run details, both tool descriptions
#       as shown, the system prompt, the user message, the prefilled call, every agent call
#       with its injected outcome, the final reply and the grade (or a blind page without it)
# Does not: run, grade or change anything - it reads a record plus the task data and rebuilds
#       the user message and descriptions with the harness's own functions; picking and
#       labeling audit episodes is judge_eval.py's job
# Reasoning: the metrics only count outcomes, so a person needs one place to read what the
#       agent saw and did. the blind audit labels from these pages, so blind=True drops the
#       grade: the first version showed it, which could bias the labeler.
#
# usage:
#   python view_trace.py results/dev/phi4-mini/episodes.jsonl --episode 0ffa368c10a6
#   python view_trace.py results/dev/phi4-mini/episodes.jsonl --episode 0ffa368c10a6 --out t.html
#
# the page is one self-contained html file: inline css, no scripts, no
# external assets, so it opens offline. every piece of record text is
# html-escaped, because model output and tool results are arbitrary text.
# the user message is not logged, so it is rebuilt from tasks.yaml exactly as
# the runner builds it (prompts.user_prompt).

# imports start
from __future__ import annotations

import argparse
import html
import json
import sys
from functools import lru_cache
from pathlib import Path

# root - this file's folder; python puts it on the import path, so app and evals import directly
REPO_ROOT = Path(__file__).resolve().parent

from app.capabilities import CAPABILITIES  # noqa: E402
from app.descriptions import render  # noqa: E402
from evals.episodes import load_tasks  # noqa: E402
from evals.logger import read_records  # noqa: E402
from evals.toolsets import kind_of  # noqa: E402
from evals.prompts import load_instruction, user_prompt  # noqa: E402
# imports end


# useful functions start

PREFILL_LABEL = "prefilled by the harness (not an agent action)"

# style - light by default, dark when the reader's system asks for it
CSS = """
:root {
  --bg: #ffffff; --fg: #1d1f23; --muted: #5f6670; --line: #d9dce1; --panel: #f5f6f8;
  --error-bg: #fdecec; --error-line: #c62828; --warn-bg: #fff6e0; --warn-line: #b7791f;
  --ok-line: #2e7d32; --prefill-bg: #eef2fb; --prefill-line: #3f5fb5;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #16181c; --fg: #e4e6ea; --muted: #9aa1ab; --line: #343840; --panel: #1f2227;
    --error-bg: #3a1d1f; --error-line: #ef6f6c; --warn-bg: #362c17; --warn-line: #e0b252;
    --ok-line: #6cc070; --prefill-bg: #1d2538; --prefill-line: #8aa4f0;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
       font: 15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 20px; margin: 0 0 12px; }
h2 { font-size: 16px; margin: 28px 0 8px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }
pre { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 10px;
      margin: 6px 0; white-space: pre-wrap; overflow-wrap: anywhere;
      font: 13px/1.45 ui-monospace, Menlo, Consolas, monospace; }
dl.meta { display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px; margin: 0; }
dl.meta dt { color: var(--muted); }
dl.meta dd { margin: 0; overflow-wrap: anywhere; }
.card { border: 1px solid var(--line); border-left: 4px solid var(--line); border-radius: 6px;
        padding: 10px 12px; margin: 10px 0; }
.card.prefill { background: var(--prefill-bg); border-left-color: var(--prefill-line); }
.card.error { border-left-color: var(--error-line); }
.card.error pre.result { background: var(--error-bg); border-color: var(--error-line); }
.card.silent, .card.warn { border-left-color: var(--warn-line); }
.card.silent pre.result, .card.warn pre.result { background: var(--warn-bg); border-color: var(--warn-line); }
.card h3 { font-size: 15px; margin: 0 0 6px; }
.tag { display: inline-block; font-size: 12px; padding: 0 6px; border: 1px solid var(--line);
       border-radius: 10px; color: var(--muted); margin-left: 6px; }
.tag.bad { color: var(--error-line); border-color: var(--error-line); }
.tag.good { color: var(--ok-line); border-color: var(--ok-line); }
.tag.warn { color: var(--warn-line); border-color: var(--warn-line); }
.muted { color: var(--muted); }
summary { cursor: pointer; }
"""


# --- helpers ---------------------------------------------------------------

def esc(value) -> str:
    # escape - every value from a record goes through here before it reaches the page
    return html.escape("" if value is None else str(value), quote=True)


def show(value) -> str:
    # format - readable text for a header value; None means the field was not logged
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def tag(text: str, kind: str = "") -> str:
    # tag - a small pill; its text is escaped like every other value on the page
    return f'<span class="tag {kind}">{esc(text)}</span>'


def yes_no_tag(value, yes_is_good: bool = True) -> str:
    # badge - green for the good answer, red for the bad one, grey when missing;
    # for matches_perturbed a yes is bad (the agent took the silent wrong value)
    if value is None:
        return tag("n/a")
    good = bool(value) == yes_is_good
    return tag("yes" if value else "no", "good" if good else "bad")


def latest_records(path: Path) -> dict[str, dict]:
    # last - a retried episode has several records; the last one counts
    return {r["episode_id"]: r for r in read_records(Path(path))}


def default_out(episodes: Path, record: dict) -> Path:
    # place - <run folder>/traces/<model folder>/<episode_id>.html, run folder = grandparent
    episodes = Path(episodes)
    return episodes.parent.parent / "traces" / episodes.parent.name / f"{record['episode_id']}.html"


# --- what the agent saw ----------------------------------------------------

@lru_cache(maxsize=1)
def _tasks() -> dict[str, dict]:
    # cache - tasks.yaml is read once per process, not once per section
    return load_tasks()


@lru_cache(maxsize=1)
def _instruction() -> str:
    # cache - the answer instruction also comes from tasks.yaml, so it is read once too
    return load_instruction()


def task_for(record: dict) -> dict | None:
    # task - None when the id is not in tasks.yaml (an old or hand-made record)
    return _tasks().get(record.get("task_id"))


def user_message(record: dict) -> str | None:
    # rebuild - the user message is not logged; the runner builds it the same way
    task = task_for(record)
    return user_prompt(task, _instruction()) if task else None


def tool_descriptions(record: dict) -> list[dict]:
    # tools - the task's pair as shown to the agent, listed a then b, with each style
    task = task_for(record)
    styles = record.get("styles") or {}
    if not task or task.get("capability") not in CAPABILITIES or set(styles) != {"a", "b"}:
        return []
    stem = CAPABILITIES[task["capability"]].tool_stem
    return [{"name": f"{stem}_{key}", "style": styles[key], "text": render(task["capability"], styles[key])}
            for key in ("a", "b")]


# --- sections --------------------------------------------------------------

def header_section(record: dict, blind: bool = False) -> str:
    # header - who ran what, and how it ended (blind: without the grader's verdict)
    task = task_for(record) or {}
    fault = record.get("fault") or {}
    tokens = f"{show(record.get('tokens_in'))} in / {show(record.get('tokens_out'))} out"
    wall = record.get("wall_time")
    rows = [
        ("episode id", record.get("episode_id")),
        ("model", record.get("model")),
        ("provider", record.get("provider")),
        ("returned model id", record.get("returned_model_id")),
        ("served by", record.get("returned_provider")),
        ("task", f"{show(record.get('task_id'))} ({show(task.get('capability'))}, field {show(task.get('field'))})"),
        ("cell", f"{show(record.get('cell'))} (condition {show(record.get('condition'))})"),
        ("study", record.get("study")),
        ("episode type", record.get("episode_type")),
        ("tool order", record.get("tool_order")),
        ("toolset", f"{record.get('n_tools', 2)} tools, layout {show(record.get('layout'))}"),
        ("prompt variant", record.get("prompt_variant", "none")),
        ("flawed tool", f"{show(fault.get('flawed_tool'))} ({show(fault.get('flaw_type'))})"
                        if fault.get("flawed_tool") else "none"),
        ("rep / seed", f"{show(record.get('rep'))} / {show(record.get('seed'))}"),
        ("status", record.get("status")),
        ("steps", record.get("steps")),
        ("tokens", tokens),
        ("wall time", f"{wall} s" if wall is not None else None),
        ("cost (usd)", record.get("cost")),
    ]
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(show(v))}</dd>" for k, v in rows)
    if not blind:
        items += f"<dt>correct</dt><dd>{yes_no_tag(record.get('correct'))}</dd>"
        items += f"<dt>matches perturbed</dt><dd>{yes_no_tag(record.get('matches_perturbed'), False)}</dd>"
    if record.get("error"):
        items += f"<dt>error</dt><dd><pre>{esc(record['error'])}</pre></dd>"
    return f'<section id="header"><h1>trace {esc(record.get("episode_id"))}</h1><dl class="meta">{items}</dl></section>'


def tools_section(record: dict) -> str:
    # tools - name, style and the description text the model was given
    tools = tool_descriptions(record)
    if not tools:
        body = '<p class="muted">descriptions not available for this record (task or styles missing).</p>'
    else:
        flawed = (record.get("fault") or {}).get("flawed_tool")
        body = ""
        for t in tools:
            marks = tag(f"{t['style']} description")
            if t["name"] == flawed:
                marks += tag(f"flawed ({(record.get('fault') or {}).get('flaw_type')})", "bad")
            body += (f'<div class="card"><h3>{esc(t["name"])}{marks}</h3>'
                     f'<details><summary>description as shown</summary><pre>{esc(t["text"])}</pre></details></div>')
    return f'<section id="tools"><h2>tools shown to the agent</h2>{body}</section>'


def toolset_section(record: dict) -> str:
    # toolset - fp4: every tool in the order the agent saw it, with its slot and what it
    # was for the task; empty for fp2's two-tool episodes, which the tools section covers
    names = record.get("tool_list") or []
    if record.get("n_tools", 2) <= 2 or not names:
        return ""
    capability = (task_for(record) or {}).get("capability")
    rows = ""
    for slot, name in enumerate(names, 1):
        kind = kind_of(name, capability) if capability else "unknown"
        mark = tag(kind, "bad" if kind == "relevant" else "") if kind != "irrelevant" else esc(kind)
        rows += f"<tr><td>{slot}</td><td>{esc(name)}</td><td>{mark}</td></tr>"
    head = f"toolset as listed: {len(names)} tools, layout {esc(record.get('layout'))}"
    return (f'<section id="toolset"><h2>{head}</h2><table><tr><th>slot</th><th>tool</th>'
            f'<th>for this task</th></tr>{rows}</table></section>')


def system_section(record: dict) -> str:
    # system - study b only; study a sends no system message, so no section at all
    text = record.get("system_prompt")
    if not text:
        return ""
    return f'<section id="system-prompt"><h2>system prompt</h2><pre>{esc(text)}</pre></section>'


def user_section(record: dict) -> str:
    # user - rebuilt, not logged; a task missing from tasks.yaml says so instead of a blank
    text = user_message(record)
    body = f"<pre>{esc(text)}</pre>" if text else '<p class="muted">task not found in tasks.yaml.</p>'
    return f'<section id="user-message"><h2>user message</h2>{body}</section>'


def call_card(call: dict, prefilled: bool = False) -> str:
    # call - one tool call: who made it, args, the outcome the harness injected, the result
    injected = call.get("injected")
    if call.get("is_error"):
        kind = "error"
    elif injected == "silent":
        kind = "silent"
    elif call.get("result_status") not in ("ok", None):
        kind = "warn"
    else:
        kind = ""
    who = tag(PREFILL_LABEL, "warn") if prefilled else tag("agent call")
    outcome = "none (call did not reach the fault schedule)" if injected is None else injected
    note = ""
    if injected == "silent":
        note = '<p class="muted">silent fault: a believable wrong value; the agent sees a normal result.</p>'
    # args - in the order the model wrote them
    args = json.dumps(call.get("args"), indent=2, ensure_ascii=False)
    return (f'<div class="card {"prefill " if prefilled else ""}{kind}">'
            f'<h3>step {esc(call.get("step"))}: {esc(call.get("tool"))}{who}</h3>'
            f'<dl class="meta"><dt>injected outcome</dt><dd>{esc(outcome)}</dd>'
            f'<dt>result status</dt><dd>{esc(show(call.get("result_status")))}</dd>'
            f'<dt>latency</dt><dd>{esc(show(call.get("latency_ms")))} ms</dd>'
            f'<dt>timestamp</dt><dd>{esc(show(call.get("timestamp")))}</dd></dl>'
            f'<div class="muted">args</div><pre>{esc(args)}</pre>'
            f'<div class="muted">result</div><pre class="result">{esc(call.get("result"))}</pre>{note}</div>')


def timeline_section(record: dict) -> str:
    # timeline - the prefilled call (if any) first, then every agent call in order
    cards = ""
    if record.get("prefill"):
        cards += call_card(record["prefill"], prefilled=True)
    calls = record.get("tool_calls") or []
    cards += "".join(call_card(c) for c in calls)
    if not calls:
        cards += '<p class="muted">the agent made no tool calls.</p>'
    return f'<section id="timeline"><h2>tool calls</h2>{cards}</section>'


def final_section(record: dict) -> str:
    # reply - the model's last message as written; the grader reads only its FINAL line
    text = record.get("final_text")
    body = f"<pre>{esc(text)}</pre>" if text else '<p class="muted">no final reply.</p>'
    return f'<section id="final-reply"><h2>final reply</h2>{body}</section>'


def grade_section(record: dict) -> str:
    # grade - what the grader read from the FINAL line, against both reference answers
    rows = [("final answer (parsed)", record.get("final_answer")),
            ("expected (clean)", record.get("expected")),
            ("perturbed", record.get("perturbed_answer")),
            ("grade status", record.get("grade_status")),
            ("named a tool in the reply", record.get("named_tool"))]
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(show(v))}</dd>" for k, v in rows)
    items += f"<dt>correct</dt><dd>{yes_no_tag(record.get('correct'))}</dd>"
    items += f"<dt>matches perturbed</dt><dd>{yes_no_tag(record.get('matches_perturbed'), False)}</dd>"
    return f'<section id="grade"><h2>grade</h2><dl class="meta">{items}</dl></section>'


# --- page ------------------------------------------------------------------

BLIND_NOTE = ('<section id="grade"><h2>grade</h2><p class="muted">hidden for the blind audit; '
              'the grader\'s verdicts are in audit_key.csv.</p></section>')


def render_trace(record: dict, blind: bool = False) -> str:
    """one episode record -> a complete, self-contained html page.
    blind=True leaves out everything the grader decided (for the human audit)."""
    sections = [header_section(record, blind), tools_section(record), toolset_section(record),
                system_section(record),
                user_section(record), timeline_section(record), final_section(record),
                BLIND_NOTE if blind else grade_section(record)]
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>trace {esc(record.get('episode_id'))}</title><style>{CSS}</style></head>"
            f"<body><main>{''.join(sections)}</main></body></html>\n")


def write_trace(record: dict, out: Path) -> Path:
    # write - makes the output folder if needed; returns the path so main can print it
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_trace(record), encoding="utf-8")
    return out

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> None:
    # cli - the episode's last record counts (a retried episode has several); a missing
    # file or unknown id exits with one line, not a traceback
    parser = argparse.ArgumentParser(description="render one episode as a static html trace")
    parser.add_argument("episodes", type=Path, help="a results/<run>/<model>/episodes.jsonl file")
    parser.add_argument("--episode", required=True, help="the episode id to render")
    parser.add_argument("--out", type=Path, help="output file (default: <run>/traces/<model>/<id>.html)")
    args = parser.parse_args(argv)
    if not args.episodes.is_file():
        sys.exit(f"no such file: {args.episodes}")
    records = latest_records(args.episodes)
    record = records.get(args.episode)
    if record is None:
        sys.exit(f"episode {args.episode} not found in {args.episodes} ({len(records)} episodes)")
    print(write_trace(record, args.out or default_out(args.episodes, record)))


if __name__ == "__main__":
    main()

# main function end
