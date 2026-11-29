# file:     tests/test_trace_tools.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  the trace viewer shows what the agent saw and escapes it; the audit sampler and scorer work
# updated:  2026-11-29

# real records come from results/dev/phi4-mini/episodes.jsonl (read only);
# every output goes to tmp_path

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import shutil
from html import escape
from pathlib import Path

import pytest

from harness.descriptions import render
from harness.episodes import load_tasks
from harness.logger import read_records
from harness.prompts import load_instruction, user_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV = REPO_ROOT / "results" / "dev" / "phi4-mini" / "episodes.jsonl"


def _load(name: str):
    # import - scripts are not a package, so load them by path
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vt = _load("view_trace")
sa = _load("sample_for_audit")

pytestmark = pytest.mark.skipif(not DEV.exists(), reason="needs results/dev/phi4-mini/episodes.jsonl")


def _records() -> list[dict]:
    return list({r["episode_id"]: r for r in read_records(DEV)}.values())


def _first(**match) -> dict:
    # pick - the first dev record whose fields satisfy every test in match
    for record in _records():
        if all(test(record.get(key)) for key, test in match.items()):
            return copy.deepcopy(record)
    pytest.skip(f"no dev record matches {sorted(match)}")


def _prefilled() -> dict:
    return _first(episode_type=lambda v: v == "prefilled", prefill=bool, tool_calls=bool)


# --- trace viewer ----------------------------------------------------------

def test_trace_header_shows_who_served_the_reply():
    # served by - openrouter's upstream provider; n/a for a local model
    page = vt.render_trace(_prefilled() | {"returned_provider": "DeepInfra"})
    assert "<dt>served by</dt><dd>DeepInfra</dd>" in page
    assert "<dt>served by</dt><dd>n/a</dd>" in vt.render_trace(_prefilled() | {"returned_provider": None})


def test_trace_shows_what_the_agent_saw():
    record = _prefilled()
    page = vt.render_trace(record)
    task = load_tasks()[record["task_id"]]
    assert record["episode_id"] in page
    assert f"<title>trace {record['episode_id']}</title>" in page
    # user message - rebuilt exactly as the runner sends it
    assert escape(user_prompt(task, load_instruction())) in page
    # descriptions - both tools' rendered text, with their names
    for key in ("a", "b"):
        assert escape(render(task["capability"], record["styles"][key])) in page
    # prefill - marked as the harness's call, with its result
    assert vt.PREFILL_LABEL in page
    assert escape(record["prefill"]["result"]) in page
    # agent calls - every tool name and result
    for call in record["tool_calls"]:
        assert escape(call["tool"]) in page
        assert escape(call["result"]) in page
        assert f"step {call['step']}:" in page
    assert escape(record["final_text"]) in page


def test_trace_shows_final_answer_and_grade():
    record = _first(final_answer=bool, correct=lambda v: v is True)
    page = vt.render_trace(record)
    assert escape(record["final_answer"]) in page
    assert escape(record["expected"]) in page
    assert escape(record["perturbed_answer"]) in page
    assert 'id="grade"' in page


def test_tool_names_match_the_capability_stem():
    record = _prefilled()
    names = [t["name"] for t in vt.tool_descriptions(record)]
    assert names[0].endswith("_a") and names[1].endswith("_b")
    assert record["prefill"]["tool"] in names
    for name in names:
        assert escape(name) in vt.render_trace(record)


def test_model_text_is_escaped():
    record = _prefilled()
    record["final_text"] = "<script>alert(1)</script>\nFINAL: 5"
    record["tool_calls"][0]["result"] = "<img src=x onerror=alert(2)>"
    record["tool_calls"][0]["args"] = {"town": "</pre><script>x</script>"}
    record["episode_id"] = "<b>id</b>"
    page = vt.render_trace(record)
    assert "<script" not in page.lower()
    assert "<img" not in page
    assert "<b>id</b>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_study_a_has_no_system_prompt_section():
    record = _first(study=lambda v: v == "A", system_prompt=lambda v: not v)
    assert 'id="system-prompt"' not in vt.render_trace(record)


def test_study_b_shows_the_note():
    record = _first(study=lambda v: v == "B", system_prompt=bool)
    page = vt.render_trace(record)
    assert 'id="system-prompt"' in page
    assert escape(record["system_prompt"]) in page


def test_no_calls_and_error_records_render():
    # crash - an error record has no calls, no reply and an error message
    record = _first(study=lambda v: v == "A")
    record.update(prefill=None, tool_calls=[], final_text="", status="error",
                  error="ProviderError: <boom>", final_answer=None)
    page = vt.render_trace(record)
    assert "the agent made no tool calls." in page
    assert "ProviderError: &lt;boom&gt;" in page
    assert vt.PREFILL_LABEL not in page


def test_silent_call_is_flagged():
    record = _first(tool_calls=bool, prefill=lambda v: v is None)
    record["tool_calls"][0]["injected"] = "silent"
    assert "silent fault" in vt.render_trace(record)


def test_matching_the_perturbed_answer_is_flagged_bad():
    record = _first(study=lambda v: v == "A")
    record.update(correct=False, matches_perturbed=True)
    page = vt.render_trace(record)
    assert page.count('<span class="tag bad">yes</span>') == 2  # header and grade
    assert '<span class="tag good">yes</span>' not in page


def test_page_is_self_contained():
    page = vt.render_trace(_prefilled())
    assert "<script" not in page and "<link" not in page and "http" not in page
    assert "prefers-color-scheme: dark" in page


def test_cli_default_path_and_missing_id(tmp_path, capsys):
    run = tmp_path / "run" / "phi4-mini"
    run.mkdir(parents=True)
    shutil.copy(DEV, run / "episodes.jsonl")
    record = _prefilled()
    vt.main([str(run / "episodes.jsonl"), "--episode", record["episode_id"]])
    out = tmp_path / "run" / "traces" / "phi4-mini" / f"{record['episode_id']}.html"
    assert out.exists() and str(out) in capsys.readouterr().out
    custom = tmp_path / "x" / "t.html"
    vt.main([str(run / "episodes.jsonl"), "--episode", record["episode_id"], "--out", str(custom)])
    assert custom.read_text() == out.read_text()
    with pytest.raises(SystemExit, match="not found"):
        vt.main([str(run / "episodes.jsonl"), "--episode", "nope"])


# --- audit sampler ---------------------------------------------------------

FAKE = "org/fake-model"


@pytest.fixture
def run_dir(tmp_path) -> Path:
    # layout - run/phi4-mini/episodes.jsonl (real) and run/org_fake-model/episodes.jsonl (fake)
    run = tmp_path / "run"
    (run / "phi4-mini").mkdir(parents=True)
    shutil.copy(DEV, run / "phi4-mini" / "episodes.jsonl")
    fake = []
    for i, record in enumerate(_records()):
        record = {**record, "model": FAKE}
        if i < 4:
            record["status"] = "error"  # crashed: never sampled
        fake.append(record)
    # retries - the last record per id counts: id 4 ends in error, id 0 ends ok
    fake.append({**fake[4], "status": "error"})
    fake.append({**fake[0], "status": "ok", "final_text": "RETRIED"})
    (run / "org_fake-model").mkdir()
    (run / "org_fake-model" / "episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in fake), encoding="utf-8")
    return run


def _csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_load_run_keeps_last_record(run_dir):
    records = {(r["model"], r["episode_id"]): r for r in sa.load_run(run_dir)}
    ids = [r["episode_id"] for r in _records()]
    assert len(records) == 2 * len(ids)
    assert records[(FAKE, ids[0])]["final_text"] == "RETRIED"
    assert records[(FAKE, ids[4])]["status"] == "error"


def test_sample_splits_models_and_grades(run_dir):
    path, rows = sa.write_sample(run_dir, n=20, seed=0)
    assert path == run_dir / "audit" / "audit_sample.csv"
    table = _csv(path)
    assert list(table[0]) == list(sa.COLUMNS)
    assert "grader_correct" not in table[0] and "final_answer" not in table[0]   # blind sheet
    key = _csv(run_dir / "audit" / "audit_key.csv")
    assert [(k["model"], k["episode_id"]) for k in key] == [(r["model"], r["episode_id"]) for r in table]
    assert len(table) == 20
    for model in (FAKE, "phi4-mini"):
        mine = [k for k in key if k["model"] == model]
        assert len(mine) == 10
        assert sum(k["grader_correct"] == "yes" for k in mine) == 5
    assert all(r["human_correct"] == "" and r["human_notes"] == "" for r in table)
    assert len({(r["model"], r["episode_id"]) for r in table}) == 20


def test_sample_odd_n_and_more_than_available(run_dir):
    _, rows = sa.write_sample(run_dir, n=5, seed=0)
    counts = {m: sum(r["model"] == m for r in rows) for m in (FAKE, "phi4-mini")}
    assert counts == {FAKE: 3, "phi4-mini": 2}
    # all - n above the pool takes every usable episode, never an error one
    _, rows = sa.write_sample(run_dir, n=10_000, seed=0)
    usable = [r for r in sa.load_run(run_dir) if r["status"] != "error"]
    assert len(rows) == len(usable)
    assert all(r["status"] != "error" for r in rows)
    ids = [r["episode_id"] for r in _records()]
    fake_ids = {r["episode_id"] for r in rows if r["model"] == FAKE}
    assert not fake_ids & set(ids[1:5]) and ids[0] in fake_ids


def test_sample_is_repeatable(run_dir):
    path, _ = sa.write_sample(run_dir, n=20, seed=0)
    first = path.read_text()
    sa.write_sample(run_dir, n=20, seed=0)
    assert path.read_text() == first
    sa.write_sample(run_dir, n=20, seed=1)
    assert path.read_text() != first


def test_sample_rows_match_records_and_traces_exist(run_dir):
    path, _ = sa.write_sample(run_dir, n=20, seed=0)
    records = {(r["model"], r["episode_id"]): r for r in sa.load_run(run_dir)}
    keys = {(k["model"], k["episode_id"]): k for k in _csv(path.parent / "audit_key.csv")}
    for row in _csv(path):
        record = records[(row["model"], row["episode_id"])]
        trace = path.parent / row["trace"]
        page = trace.read_text()
        assert trace.exists() and record["episode_id"] in page
        # blind - the audit trace hides the grade; the key holds it
        assert "hidden for the blind audit" in page and "final answer (parsed)" not in page
        assert row["final_text"] == record["final_text"]
        assert keys[(row["model"], row["episode_id"])]["grader_correct"] == ("yes" if record["correct"] else "no")
        task = load_tasks()[record["task_id"]]
        assert row["question"] == user_prompt(task, load_instruction())


def test_sample_refuses_to_overwrite_labels(run_dir):
    path, _ = sa.write_sample(run_dir, n=20, seed=0)
    table = _csv(path)
    table[3]["human_correct"] = "yes"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sa.COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    labeled = path.read_text()
    with pytest.raises(FileExistsError, match="human labels"):
        sa.write_sample(run_dir, n=20, seed=1)
    with pytest.raises(SystemExit, match="human labels"):
        sa.main([str(run_dir), "--n", "20", "--seed", "1"])
    assert path.read_text() == labeled


# --- scoring ---------------------------------------------------------------

def _write_labels(run: Path, labels: list[tuple[str, str]]) -> None:
    # csv - the labeler's sheet and the grader's key; only the columns the scorer reads need values
    (run / "audit").mkdir(parents=True, exist_ok=True)
    sheet = [{c: "" for c in sa.COLUMNS} | {"model": "m", "episode_id": f"e{i}", "expected": "1.00",
                                             "human_correct": human, "human_notes": f"note {i}"}
             for i, (_, human) in enumerate(labels)]
    key = [{c: "" for c in sa.KEY_COLUMNS} | {"model": "m", "episode_id": f"e{i}",
                                               "final_answer": f"{i}.00", "grader_correct": grader}
           for i, (grader, _) in enumerate(labels)]
    sa.write_csv(run / "audit" / "audit_sample.csv", sa.COLUMNS, sheet)
    sa.write_csv(run / "audit" / "audit_key.csv", sa.KEY_COLUMNS, key)


def test_score_agreement_and_kappa(tmp_path, capsys):
    # worked by hand - 10 labeled rows (row 10 is blank, so skipped):
    #   grader yes on 6 rows: human yes on 4, no on 2 (rows e4, e5 disagree)
    #   grader no  on 4 rows: human no on all 4
    #   observed agreement = (4 + 4) / 10 = 0.8
    #   human yes rate = 4/10 = 0.4, grader yes rate = 6/10 = 0.6
    #   chance = 0.4 * 0.6 + 0.6 * 0.4 = 0.48
    #   kappa = (0.8 - 0.48) / (1 - 0.48) = 0.32 / 0.52 = 8/13 = 0.615
    labels = [("yes", "yes"), ("yes", "TRUE"), ("yes", "1"), ("yes", " Yes "),
              ("yes", "no"), ("yes", "False"),
              ("no", "no"), ("no", "0"), ("no", "false"), ("no", "NO"),
              ("no", "")]
    run = tmp_path / "run"
    _write_labels(run, labels)
    report = sa.score(run)
    assert "labeled rows: 10 of 11" in report
    assert "agreement: 8/10 (80.0%)" in report
    assert "cohen's kappa: 0.615" in report
    assert "disagreements: 2" in report
    assert "episode=e4" in report and "episode=e5" in report and "note 4" in report
    assert "episode=e0 " not in report
    assert (run / "audit" / "audit_agreement.txt").read_text() == report
    sa.main([str(run), "--score"])
    assert capsys.readouterr().out == report


def test_kappa_edge_cases():
    assert sa.cohen_kappa([(True, True)] * 3) is None  # one label only: undefined
    assert sa.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert sa.cohen_kappa([(True, False), (False, True)]) == -1.0


def test_score_rejects_bad_and_missing_labels(tmp_path):
    run = tmp_path / "run"
    _write_labels(run, [("yes", "maybe")])
    with pytest.raises(ValueError, match="maybe"):
        sa.score(run)
    _write_labels(run, [("yes", ""), ("no", "")])
    with pytest.raises(ValueError, match="no human_correct labels"):
        sa.score(run)
    with pytest.raises(SystemExit):
        sa.main([str(tmp_path / "missing"), "--score"])


def test_blind_trace_hides_the_grade_and_the_normal_one_shows_it():
    record = _first(correct=lambda v: v is True)
    blind, full = vt.render_trace(record, blind=True), vt.render_trace(record)
    assert "final answer (parsed)" not in blind and "matches perturbed" not in blind
    assert "hidden for the blind audit" in blind
    assert "final answer (parsed)" in full and "matches perturbed" in full
