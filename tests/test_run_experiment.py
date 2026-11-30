# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - the runner resumes, retries, replays from cache, guards the budget, runs in parallel
# Does: runs small configs through run_experiment.run_config and checks records and manifests,
#       resume, --retry-errors, --rerun, --models, cache replay, the budget stop, workers,
#       and which timeouts and cut-off replies count as errors
# Does not: call a real model or provider - replies come from tests/fakes.py and costs are
#       set by hand - or write outside tmp_path
# Reasoning: a wrong resume or retry rule loses records or pays for episodes twice.
#       mutation checks (a resume that forgets the log, the old error-only retry rule,
#       --rerun ignored) each made a test here fail.
#
# small configs over the real stdio servers, with a scripted fake model

# imports start
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import harness.episodes as episodes
from harness.capabilities import CAPABILITIES
from harness.episodes import load_tasks
from harness.logger import read_records, write_record
from tests.fakes import BrokenModel, ScriptedModel
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
# load - scripts/ is not a package, so run_experiment is loaded by its path
_spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

# right - fc-01's correct FINAL line, computed from the capability, never typed in
TASK = load_tasks()["fc-01"]
CAP = CAPABILITIES["forecast"]()
RIGHT = f"FINAL: {CAP.answer(CAP.lookup(**TASK['args']), TASK['field'])}"


def _config(**overrides) -> dict:
    # config - one model, one task, two cells, one order: 2 episodes; overrides replace keys
    return {"name": "t", "models": ["phi4-mini"], "tasks": ["fc-01"],
            "cells": ["C0", "C4-explicit-prefilled"], "tool_orders": ["ab"], "reps": 1} | overrides


def _factory(provider="ollama", cost=None, broken_cell=None):
    # model - calls tool a once, then answers; optionally a reported cost or a crash
    def make(spec):
        meta = {"token_usage": {"cost": cost}} if cost is not None else {}
        cls = BrokenModel if spec.cell == broken_cell else ScriptedModel
        model = cls(calls=[("forecast_lookup_a", TASK["args"])], answer=RIGHT, response_metadata=meta)
        return model, {"model": spec.model, "provider": provider, "settings": {}}
    return make


def _run(tmp_path, config=None, **kwargs):
    # run - results and cache under tmp_path, log silenced, the scripted model by default
    kwargs.setdefault("model_factory", _factory())
    return rx.run_config(config or _config(), results=tmp_path / "results", cache=tmp_path / "cache",
                         log=lambda *a: None, **kwargs)


def _file(tmp_path, model="phi4-mini", run="t") -> Path:
    # file - where run_config writes this model's records
    return tmp_path / "results" / run / model / "episodes.jsonl"

# useful functions end


# tests start

def test_first_run_writes_every_record_and_a_manifest(tmp_path):
    # first - both episodes logged ok under the run name, and one manifest line saying what ran
    summary = _run(tmp_path)
    assert (summary["ran"], summary["skipped"]) == (2, 0)
    records = read_records(_file(tmp_path))
    assert {r["cell"] for r in records} == {"C0", "C4-explicit-prefilled"}
    assert all(r["run"] == "t" and r["status"] == "ok" for r in records)
    manifests = read_records(_file(tmp_path).parent / "manifest.jsonl")
    assert len(manifests) == 1
    manifest = manifests[0]
    assert (manifest["config"]["name"], manifest["model"]) == ("t", "phi4-mini")
    # commit - a 40-character sha inside a git checkout, null in a copy without .git (the zip)
    in_git = (REPO_ROOT / ".git").exists()
    assert (len(manifest["git_commit"]) == 40) if in_git else manifest["git_commit"] is None
    assert set(manifest["hashes"]) == {"conditions", "tasks", "facts", "templates", "world"}


def test_rerun_skips_everything_already_logged(tmp_path):
    # resume - the same command again runs nothing and duplicates no record
    _run(tmp_path)
    again = _run(tmp_path)
    assert (again["ran"], again["skipped"]) == (0, 2)
    assert len(read_records(_file(tmp_path))) == 2
    # nothing ran, so the manifest gets no new line
    assert len(read_records(_file(tmp_path).parent / "manifest.jsonl")) == 1


def test_each_model_keeps_its_own_manifest(tmp_path, monkeypatch):
    # the pilot pattern: the local model first, another model into the same run later
    monkeypatch.setitem(episodes.MODELS, "other-model", {"backend": "ollama", "model": "x"})
    _run(tmp_path, _config(models=["phi4-mini"]))
    first = (_file(tmp_path).parent / "manifest.jsonl").read_text()
    _run(tmp_path, _config(models=["other-model"]))
    assert (_file(tmp_path).parent / "manifest.jsonl").read_text() == first      # untouched
    other = read_records(_file(tmp_path, model="other-model").parent / "manifest.jsonl")
    assert [m["model"] for m in other] == ["other-model"]
    assert not (tmp_path / "results" / "t" / "manifest.json").exists()


def test_manifest_logs_the_config_path_without_the_local_folder(tmp_path):
    # inside the repo -> relative to it; outside -> the file name only; none -> none
    def logged(path):
        return rx.manifest(_config(), path, "phi4-mini")["config_path"]
    assert logged(REPO_ROOT / "configs" / "smoke.yaml") == "configs/smoke.yaml"
    assert logged(tmp_path / "elsewhere" / "my.yaml") == "my.yaml"
    assert logged(None) is None


def test_models_flag_picks_a_subset_and_rejects_others():
    # subset - --models may only narrow the config; an unknown or empty list fails loudly
    config = _config(models=["phi4-mini", "gpt-oss-20b"], budget_usd=1.0)
    assert rx.select_models(config, "gpt-oss-20b")["models"] == ["gpt-oss-20b"]
    # "all" in the config means every known model
    assert rx.select_models(_config(models="all"), " qwen3.8-27b ,phi4-mini")["models"] == ["qwen3.8-27b", "phi4-mini"]
    with pytest.raises(ValueError, match="not in the config's models"):
        rx.select_models(config, "qwen3.8-27b")
    with pytest.raises(ValueError, match="not in the config's models"):
        rx.select_models(config, " , ")


def test_retry_errors_reruns_only_the_errored_episode(tmp_path):
    # retry - an error stays until --retry-errors, which reruns only it and appends the new record
    first = _run(tmp_path, model_factory=_factory(broken_cell="C0"))
    assert first["models"]["phi4-mini"]["status"] == {"error": 1, "ok": 1}
    assert _run(tmp_path)["ran"] == 0                       # errors are kept unless asked
    retried = _run(tmp_path, retry_errors=True)
    assert retried["ran"] == 1
    assert len(read_records(_file(tmp_path))) == 3           # appended, never rewritten
    assert retried["models"]["phi4-mini"]["status"] == {"ok": 2}


def test_a_fresh_results_folder_replays_from_the_cache(tmp_path):
    # replay - a new run name over the same cache asks the model nothing, so a replay is free
    _run(tmp_path)
    replay = rx.run_config(_config(name="t2"), results=tmp_path / "results", cache=tmp_path / "cache",
                           model_factory=_factory(), log=lambda *a: None)
    records = read_records(_file(tmp_path, run="t2"))
    assert replay["ran"] == 2
    assert all(r["cache_misses"] == 0 and r["cache_hits"] > 0 for r in records)


def test_one_file_per_model(tmp_path, monkeypatch):
    # split - two models in one run write two separate files, two records each
    monkeypatch.setitem(episodes.MODELS, "other-model", {"backend": "ollama", "model": "x"})
    _run(tmp_path, _config(models=["phi4-mini", "other-model"]))
    assert len(read_records(_file(tmp_path))) == 2
    assert len(read_records(_file(tmp_path, model="other-model"))) == 2


def test_paid_model_needs_a_budget(tmp_path, monkeypatch):
    # budget - a paid model with no budget_usd is refused before any episode runs
    monkeypatch.setitem(episodes.MODELS, "paid-x", {"backend": "openrouter", "model": "x"})
    with pytest.raises(ValueError, match="budget_usd is required"):
        _run(tmp_path, _config(models=["paid-x"]))


def test_budget_guard_stops_the_run(tmp_path, monkeypatch):
    # each episode makes 2 paid replies at $0.0015 = $0.003, over the $0.002 limit
    monkeypatch.setitem(episodes.MODELS, "paid-x", {"backend": "openrouter", "model": "x"})
    summary = _run(tmp_path, _config(models=["paid-x"], budget_usd=0.002),
                   model_factory=_factory(provider="openrouter", cost=0.0015))
    assert summary["ran"] == 1 and summary["stopped"].startswith("budget reached")
    # resume - the spend is remembered, so a rerun stops before spending more
    again = _run(tmp_path, _config(models=["paid-x"], budget_usd=0.002),
                 model_factory=_factory(provider="openrouter", cost=0.0015))
    assert again["ran"] == 0 and again["stopped"].startswith("budget reached")


def test_paid_reply_without_a_cost_stops_the_run(tmp_path, monkeypatch):
    # unknown - a paid reply with no cost stops the run after one episode, even under $5
    monkeypatch.setitem(episodes.MODELS, "paid-x", {"backend": "openrouter", "model": "x"})
    summary = _run(tmp_path, _config(models=["paid-x"], budget_usd=5.0),
                   model_factory=_factory(provider="openrouter"))
    assert summary["ran"] == 1 and "no reported cost" in summary["stopped"]


def test_two_workers_give_the_same_records_as_one(tmp_path):
    # workers - threads change the order records are written in, not what they hold
    config = _config(cells=["C0", "C1", "C3-explicit", "C4-explicit-prefilled"], tool_orders=["ab", "ba"])
    serial = _run(tmp_path / "one", config, workers=1)
    parallel = _run(tmp_path / "two", config, workers=2)
    assert serial["ran"] == parallel["ran"] == 8
    pick = lambda r: (r["episode_id"], r["status"], r["final_answer"],
                      tuple((c["tool"], c["result"]) for c in r["tool_calls"]))
    one = sorted(map(pick, read_records(_file(tmp_path / "one"))))
    two = sorted(map(pick, read_records(_file(tmp_path / "two"))))
    assert one == two


def test_a_runaway_episode_is_logged_as_timeout_not_retried(tmp_path):
    # the model replied (a tool call), then its next reply never ends: model behavior
    from harness.cache import ResponseCache
    from harness.episodes import spec_for
    from harness.runner import run_spec
    from tests.fakes import SlowAfterFirstModel
    model = SlowAfterFirstModel(calls=[("forecast_lookup_a", TASK["args"])])
    record = run_spec(spec_for("fc-01", "C0"), model=model, store=ResponseCache(tmp_path), timeout=5)
    assert record["status"] == "timeout" and "passed 5 s" in record["error"]
    assert record["cache_misses"] == 1 and record["wall_time"] < 15
    assert not rx.retryable(record)


def test_a_request_that_never_replies_is_an_error(tmp_path):
    # not one model reply came back: a stuck request, not model behavior
    from harness.cache import ResponseCache
    from harness.episodes import spec_for
    from harness.runner import run_spec
    from tests.fakes import SlowModel
    record = run_spec(spec_for("fc-01", "C0"), model=SlowModel(), store=ResponseCache(tmp_path), timeout=0.5)
    assert record["status"] == "error" and "no model reply within 0.5 s" in record["error"]
    assert record["cache_hits"] + record["cache_misses"] == 0
    assert rx.retryable(record)


def test_a_reply_cut_off_by_the_provider_makes_the_episode_an_error(tmp_path):
    # cutoff - a reply ending with finish_reason "error" makes the episode an error that
    # --retry-errors reruns; "stop" is a normal ok episode
    from harness.cache import ResponseCache
    from harness.episodes import spec_for
    from harness.runner import run_spec
    spec = spec_for("fc-01", "C0")

    def model(reason):
        # model - the usual script, every reply ending with the given finish_reason
        return ScriptedModel(calls=[("forecast_lookup_a", TASK["args"])], answer=RIGHT,
                             response_metadata={"finish_reason": reason})
    cut = run_spec(spec, model=model("error"), store=ResponseCache(tmp_path / "a"))
    assert cut["status"] == "error" and "finish_reason 'error'" in cut["error"]
    assert cut["finish_reasons"] == ["error", "error"] and rx.retryable(cut)
    fine = run_spec(spec, model=model("stop"), store=ResponseCache(tmp_path / "b"))
    assert (fine["status"], fine["correct"], fine["finish_reasons"]) == ("ok", True, ["stop", "stop"])


def test_rerun_runs_named_episodes_again_and_rejects_unknown_ids(tmp_path):
    # rerun - a named id runs again even when its last record is ok; an unknown id is an
    # error, not a silent no-op
    _run(tmp_path)
    first = {r["cell"]: r for r in read_records(_file(tmp_path))}
    again = _run(tmp_path, rerun={first["C0"]["episode_id"]})
    assert again["ran"] == 1 and len(read_records(_file(tmp_path))) == 3    # appended
    with pytest.raises(ValueError, match="not among this config's episodes"):
        _run(tmp_path, rerun={"not-an-id"})


def test_retry_errors_reruns_a_stuck_timeout_but_not_a_real_one(tmp_path):
    # stuck - an old timeout with no model reply is rerun by --retry-errors; one after the
    # model replied is model behavior and stays
    _run(tmp_path)
    first = {r["cell"]: r for r in read_records(_file(tmp_path))}
    # records as logged before the fix: a timeout with no model reply (stuck), and a
    # timeout after 2 replies (the model's own behavior)
    write_record(_file(tmp_path), first["C0"] | {"status": "timeout", "cache_hits": 0, "cache_misses": 0})
    write_record(_file(tmp_path), first["C4-explicit-prefilled"] | {"status": "timeout", "cache_misses": 2})
    assert _run(tmp_path)["ran"] == 0                       # nothing without the flag
    assert _run(tmp_path, retry_errors=True)["ran"] == 1    # only the stuck one
    last = {r["cell"]: r for r in read_records(_file(tmp_path))}
    assert (last["C0"]["status"], last["C4-explicit-prefilled"]["status"]) == ("ok", "timeout")


def test_every_ollama_reply_is_capped():
    # cap - one uncapped phi-4-mini reply ran 9+ minutes and stalled the dev run; the
    # sampling settings and the passed-in seed are checked too
    from harness.models import MAX_OUTPUT_TOKENS, MODELS, ollama_kwargs
    kwargs = ollama_kwargs(MODELS["phi4-mini"], seed=3)
    assert kwargs["num_predict"] == MAX_OUTPUT_TOKENS == 1024
    assert (kwargs["temperature"], kwargs["top_p"], kwargs["seed"]) == (0.5, 1.0, 3)

# tests end
