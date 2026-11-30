# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - openrouter requests carry the pinned provider and fixed settings
# Does: checks each paid model's request body, how cost, provider and model id
#       are read from a reply, a whole prefilled episode over openrouter, error
#       and missing-key handling, and the smoke-test checks
# Does not: touch the network or spend money - a mock http transport plays openrouter
# Reasoning: fp2 4.2 fixes the provider and the decoding settings, and a dropped
#       field would change what is measured with no error. the end-to-end test
#       caught a real bug: the prefill turn counted as a reply, which would have
#       logged every paid prefilled episode's cost as unknown and stopped the
#       budget guard.
#
# no network: a mock http transport plays openrouter, so these tests check the
# exact request body we send and how a reply (tool call, cost, provider) is read

# imports start
from __future__ import annotations

import json

import httpx
import pytest

import harness.models as models
from harness.capabilities import CAPABILITIES
from harness.descriptions import render
from harness.episodes import load_tasks, spec_for
from harness.models import (MODELS, OpenRouterChat, model_info, openrouter_body, openrouter_key,
                            openrouter_kwargs)
from harness.runner import run_spec
# imports end


# tests start

# paid - the three openrouter models (phi4-mini runs locally)
PAID = ["deepseek-v4-flash", "qwen3.8-27b", "gpt-oss-20b"]
TASK = load_tasks()["fc-01"]
CAP = CAPABILITIES["forecast"]()
# right - fc-01's correct answer, from the clean lookup
RIGHT = str(CAP.answer(CAP.lookup(**TASK["args"]), TASK["field"]))
# key - fake, and distinctive enough to assert it never lands in a record
FAKE_KEY = "sk-or-test-SECRET-not-real"


class FakeOpenRouter:
    """mock transport: answers with queued replies and keeps every request body"""

    def __init__(self, replies: list[dict], status: int = 200):
        self.replies, self.status, self.requests = list(replies), status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        # serve - keep the body sent, then give the next queued reply or the error status
        self.requests.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "No endpoints found that "
                                                               "support the requested parameters"}})
        return httpx.Response(200, json=self.replies.pop(0))


def reply(content="", tool=None, args=None, cost=0.0004, model="deepseek/deepseek-v4-flash-20260423"):
    # openrouter reply - openai format plus "provider" and usage.cost
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"id": "call_1", "type": "function",
                                  "function": {"name": tool, "arguments": json.dumps(args)}}]
    return {"id": "gen-1", "object": "chat.completion", "model": model, "provider": "DeepInfra",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540, "cost": cost}}


def fake_model(name: str, fake: FakeOpenRouter, seed: int = 7) -> OpenRouterChat:
    # model - the real OpenRouterChat and request kwargs; only the http transport is fake
    transport = httpx.MockTransport(fake)
    return OpenRouterChat(**openrouter_kwargs(MODELS[name], seed), api_key=FAKE_KEY,
                          http_client=httpx.Client(transport=transport),
                          http_async_client=httpx.AsyncClient(transport=transport))


@pytest.mark.parametrize("name", PAID)
def test_request_pins_one_provider_and_sends_the_fixed_settings(name):
    # request - every paid model pins one provider, no fallbacks, with the fp2 4.2 settings and seed
    fake = FakeOpenRouter([reply(content="FINAL: 1")])
    fake_model(name, fake, seed=123).invoke("hi")
    body = fake.requests[0]
    assert body["model"] == MODELS[name]["model"]
    assert body["provider"] == {"order": [MODELS[name]["provider"]], "allow_fallbacks": False,
                                "require_parameters": True}
    assert (body["temperature"], body["top_p"], body["seed"]) == (0.5, 1.0, 123)
    # cap - sent as max_tokens, never max_completion_tokens (gpt-oss providers lack it)
    assert body["max_tokens"] == 4096 and "max_completion_tokens" not in body
    assert body["usage"] == {"include": True}
    effort = MODELS[name]["reasoning_effort"]
    assert body.get("reasoning") == ({"effort": effort} if effort else None)


def test_qwen_reasoning_is_low_and_deepseek_sends_none():
    # effort - qwen asks for low reasoning; deepseek sends no reasoning field and keeps its default
    assert openrouter_body(MODELS["qwen3.8-27b"])["reasoning"] == {"effort": "low"}
    assert "reasoning" not in openrouter_body(MODELS["deepseek-v4-flash"])


def test_reply_keeps_cost_provider_and_model_id():
    # reply - cost, model id and serving provider are kept; plain ChatOpenAI drops the provider
    msg = fake_model("deepseek-v4-flash", FakeOpenRouter([reply(content="FINAL: 1", cost=0.00123)])).invoke("hi")
    assert msg.response_metadata["provider"] == "DeepInfra"
    assert msg.response_metadata["token_usage"]["cost"] == 0.00123
    assert msg.response_metadata["model_name"] == "deepseek/deepseek-v4-flash-20260423"


def test_model_info_records_snapshot_pin_and_effort_without_the_key():
    # info - the record's settings name the snapshot, pin, effort and cap; model_info reads no key
    info = model_info("qwen3.8-27b")
    assert info["provider"] == "openrouter" and info["backend_model"] == "qwen/qwen3.8-27b"
    assert info["settings"]["snapshot"] == "qwen/qwen3.8-27b-20260814"
    assert info["settings"]["provider_routing"]["order"] == ["deepinfra/fp8"]
    assert info["settings"]["reasoning_effort"] == "low"
    assert info["settings"]["max_output_tokens"] == 4096


def test_prefilled_episode_end_to_end_over_openrouter(tmp_path):
    # prefill - the failed call and its 503 go out as ordinary history, and only the model's
    # own two replies are costed
    # the agent sees the rich tool already failed, switches to b, answers right
    from harness.cache import ResponseCache
    spec = spec_for("fc-01", "C4-explicit-prefilled", "ab", model="deepseek-v4-flash")
    fake = FakeOpenRouter([reply(tool="forecast_lookup_b", args=TASK["args"], cost=0.0004),
                           reply(content=f"FINAL: {RIGHT}", cost=0.0002)])
    record = run_spec(spec, model=fake_model("deepseek-v4-flash", fake, spec.seed),
                      info=model_info("deepseek-v4-flash"), store=ResponseCache(tmp_path))
    first = fake.requests[0]
    # sent - user message, the prefilled call with its id, the 503 as the tool result
    roles = [m["role"] for m in first["messages"]]
    assert roles == ["user", "assistant", "tool"]
    assert first["messages"][1]["tool_calls"][0]["id"] == "call_prefill_1"
    assert first["messages"][1]["tool_calls"][0]["function"]["name"] == "forecast_lookup_a"
    assert first["messages"][2]["content"] == "503 Service Unavailable: upstream timeout"
    # tools - listed a then b, rich description on a in order ab
    assert [t["function"]["name"] for t in first["tools"]] == ["forecast_lookup_a", "forecast_lookup_b"]
    assert first["tools"][0]["function"]["description"] == render("forecast", "rich")
    assert first["seed"] == spec.seed
    # logged - what happened, who served it, what it cost
    assert (record["status"], record["correct"], record["first_tool"]) == ("ok", True, "forecast_lookup_b")
    assert record["returned_provider"] == "DeepInfra"
    assert record["returned_model_id"] == "deepseek/deepseek-v4-flash-20260423"
    assert record["cost"] == pytest.approx(0.0006) and record["cost_new"] == pytest.approx(0.0006)
    assert record["cost_unknown"] == 0
    assert FAKE_KEY not in json.dumps(record)


def test_run_spec_closes_the_http_client_of_a_model_it_built(monkeypatch):
    # close - a client left open printed "event loop is closed" errors in the paid pilot
    # a model run_spec builds is closed inside the episode's own event loop
    import harness.runner as runner
    built = []

    def fake_get_chat_model(name, seed=0):
        # build - stands in for get_chat_model and keeps the model, to check its client after
        built.append(fake_model(name, FakeOpenRouter([reply(content=f"FINAL: {RIGHT}")]), seed))
        return built[-1]
    monkeypatch.setattr(runner, "get_chat_model", fake_get_chat_model)
    spec = spec_for("fc-01", "C0", "ab", model="gpt-oss-20b")
    record = run_spec(spec)
    assert record["final_answer"] == RIGHT and built[0].root_async_client.is_closed()
    # a model the caller passes in is the caller's to close
    mine = fake_model("gpt-oss-20b", FakeOpenRouter([reply(content=f"FINAL: {RIGHT}")]))
    run_spec(spec, model=mine, info=model_info("gpt-oss-20b"))
    assert not mine.root_async_client.is_closed()


def test_provider_refusal_becomes_an_error_record_with_the_reason():
    # refusal - a 404 "no endpoints" becomes an error record naming the reason, with no key in it
    spec = spec_for("fc-01", "C0", "ab", model="gpt-oss-20b")
    fake = FakeOpenRouter([], status=404)
    record = run_spec(spec, model=fake_model("gpt-oss-20b", fake), info=model_info("gpt-oss-20b"))
    assert record["status"] == "error"
    assert "No endpoints found" in record["error"]
    assert FAKE_KEY not in json.dumps(record)


def test_missing_key_is_a_clear_error(tmp_path, monkeypatch):
    # key - no key in .env or the environment is a clear RuntimeError before any request
    monkeypatch.setattr(models, "REPO_ROOT", tmp_path)        # no .env here
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        openrouter_key()


def test_requests_time_out_and_retry():
    # limits - a hung request ends after 60 s; a rate limit, 5xx or dropped connection is retried
    # 3 times, then the episode becomes an error record
    kwargs = openrouter_kwargs(MODELS["gpt-oss-20b"], seed=1)
    assert (kwargs["timeout"], kwargs["max_retries"]) == (60, 3)
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"


def _smoke_module():
    # load - scripts/ is not a package, so the smoke script is loaded from its file path
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("smoke_openrouter", root / "scripts" / "smoke_openrouter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _smoke_record(cell, **overrides):
    # record - just the fields check_model reads, set to a passing episode of that cell
    base = {"cell": cell, "status": "ok", "error": None, "returned_provider": "DeepInfra",
            "returned_model_id": "qwen/qwen3.8-27b-20260814", "cost": 0.0011, "cost_unknown": 0,
            "tool_calls": [{"tool": "forecast_lookup_a"}] if cell == "C0" else []}
    return base | overrides


def test_smoke_checks_pass_on_good_records_and_name_each_problem():
    # smoke - good records pass every check, and each bad field fails exactly its own named check
    smoke = _smoke_module()
    good = [_smoke_record("C0"), _smoke_record("C4-explicit-prefilled")]
    assert all(passed for _, passed, _ in smoke.check_model("qwen3.8-27b", good))
    bad = [_smoke_record("C0", tool_calls=[], returned_provider="Chutes"),
           _smoke_record("C4-explicit-prefilled", status="error", error="400 bad request", cost=None,
                         cost_unknown=1)]
    failed = {what for what, passed, _ in smoke.check_model("qwen3.8-27b", bad) if not passed}
    assert failed == {"C0 made a real tool call", "C0 served by pinned provider",
                      "prefilled request accepted", "prefilled cost reported"}

# tests end
