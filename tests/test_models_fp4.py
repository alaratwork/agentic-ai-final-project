# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - fp4's model settings: the vllm backend, the openrouter fallback models,
#       phi-4-mini's context, the overflow guard
# Does: checks the exact request a vllm model sends (through a mock http transport), that
#       a vllm model without a pinned revision is refused, what the record says about a
#       vllm model, that vllm and ollama need no budget, phi-4-mini's 16384-token context,
#       and that an over-long local prompt is logged as context_overflow
# Does not: start a vllm server or touch the network - the mock transport plays the server
# Reasoning: the vllm models only run once the gpu account is active, so everything about
#       their requests is checked offline now; a dropped field would change what is
#       measured with no error, as for openrouter (test_openrouter.py).

# imports start
from __future__ import annotations

import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

import app.models as models
from app.models import MODELS, get_chat_model, model_info, openrouter_body, vllm_kwargs
from evals.episodes import expand_episodes, spec_for
from evals.runner import run_spec
from tests.fakes import ScriptedModel
# imports end


# useful functions start

class FakeVllm:
    """mock transport: answers every request with one reply and keeps each request body"""

    def __init__(self):
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        # serve - keep the body, answer like vllm's openai-compatible server
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": self.requests[-1]["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "FINAL: 1"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}})


def fake_vllm_model(name: str, fake: FakeVllm, seed: int = 7) -> ChatOpenAI:
    # model - the real request settings; only the http transport is fake
    transport = httpx.MockTransport(fake)
    return ChatOpenAI(**vllm_kwargs(MODELS[name], seed), http_client=httpx.Client(transport=transport),
                      http_async_client=httpx.AsyncClient(transport=transport))

# useful functions end


# tests start

def test_qwen3_8b_request_has_the_fixed_settings_and_thinking_off():
    # request - hugging face id, fp2's decoding, the seed, the cap, thinking off, no provider
    fake = FakeVllm()
    fake_vllm_model("qwen3-8b", fake, seed=123).invoke("hi")
    body = fake.requests[0]
    assert body["model"] == "Qwen/Qwen3-8B"
    assert (body["temperature"], body["top_p"], body["seed"], body["max_tokens"]) == (0.5, 1.0, 123, 4096)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "provider" not in body and "reasoning_effort" not in body


def test_gpt_oss_120b_asks_for_low_reasoning_like_gpt_oss_20b():
    # effort - the larger gpt-oss gets the same provider and reasoning effort as the smaller one
    big, small = MODELS["gpt-oss-120b"], MODELS["gpt-oss-20b"]
    assert openrouter_body(big)["reasoning"] == {"effort": "low"} == openrouter_body(small)["reasoning"]
    assert big["provider"] == small["provider"] == "deepinfra/bf16"


def test_openrouter_fallback_models_keep_the_gpu_settings():
    # fallback - qwen3-14b runs with thinking off, as qwen3-8b did, and the record says so;
    # mistral's provider takes no reasoning field, so none is sent
    assert openrouter_body(MODELS["qwen3-14b"])["reasoning"] == {"enabled": False}
    assert model_info("qwen3-14b")["settings"]["reasoning"] == {"enabled": False}
    assert "reasoning" not in openrouter_body(MODELS["mistral-small-3.2"])
    assert "reasoning" not in model_info("gpt-oss-20b")["settings"]
    assert {MODELS[m]["provider"].split("/")[0] for m in ("gpt-oss-120b", "mistral-small-3.2",
                                                          "qwen3-14b")} == {"deepinfra"}


def test_server_address_comes_from_the_environment(monkeypatch):
    # where - the job script points the client at the node's vllm server
    monkeypatch.setenv("VLLM_BASE_URL", "http://gpu042:8123/v1")
    assert vllm_kwargs(MODELS["qwen3-8b"], 1)["base_url"] == "http://gpu042:8123/v1"
    monkeypatch.delenv("VLLM_BASE_URL")
    assert vllm_kwargs(MODELS["qwen3-8b"], 1)["base_url"] == "http://localhost:8000/v1"


def test_vllm_model_without_a_pinned_revision_is_refused(monkeypatch):
    # pin - no revision, no run; with one, the model is built
    monkeypatch.setitem(MODELS["qwen3-8b"], "revision", None)
    with pytest.raises(RuntimeError, match="no pinned revision"):
        get_chat_model("qwen3-8b")
    monkeypatch.setitem(MODELS["qwen3-8b"], "revision", "abc123")
    assert isinstance(get_chat_model("qwen3-8b", seed=3), ChatOpenAI)


def test_record_says_which_weights_answered_and_where(monkeypatch):
    # info - revision, parser, dtype, vllm version and gpu go into every record's settings
    monkeypatch.setitem(MODELS["qwen3-8b"], "revision", "def456")
    monkeypatch.setenv("VLLM_VERSION", "0.0.test")
    monkeypatch.setenv("GPU_NAME", "NVIDIA A40")
    info = model_info("qwen3-8b")
    assert info["provider"] == "vllm" and info["backend_model"] == "Qwen/Qwen3-8B"
    settings = info["settings"]
    assert (settings["revision"], settings["tool_parser"], settings["vllm_version"], settings["gpu"]) == (
        "def456", "hermes", "0.0.test", "NVIDIA A40")


def test_only_openrouter_models_need_a_budget():
    # budget - the gpu and local models are free; a paid model in the config needs one
    free = {"name": "t", "models": ["phi4-mini", "qwen3-8b"], "tasks": ["fc-01"], "cells": ["C0"],
            "tool_orders": ["ab"], "reps": 1}
    assert len(expand_episodes(free)) == 2
    with pytest.raises(ValueError, match="budget_usd is required"):
        expand_episodes(free | {"models": ["qwen3-8b", "gpt-oss-20b"]})


def test_phi4_mini_has_room_for_a_50_tool_list():
    # context - 16384 tokens for fp4, sent with every request
    assert MODELS["phi4-mini"]["num_ctx"] == 16384
    assert models.ollama_kwargs(MODELS["phi4-mini"], 1)["num_ctx"] == 16384


def test_overlong_local_prompt_is_logged_as_context_overflow():
    # guard - a reported prompt filling 0.45 of the window looks like ollama's cut; the
    # scripted model reports about 100 input tokens per reply
    small = {"model": "phi4-mini", "provider": "ollama", "settings": {"num_ctx": 200}}
    big = {"model": "phi4-mini", "provider": "ollama", "settings": {"num_ctx": 16384}}
    spec = spec_for("fc-01", "C0")
    assert run_spec(spec, model=ScriptedModel(), info=small)["status"] == "context_overflow"
    assert run_spec(spec, model=ScriptedModel(), info=big)["status"] == "no_tool_call"

# tests end


def test_the_vllm_model_is_pinned():
    # pinned - qwen3-8b is the one vllm model left (2026-12-13), at a 40-character commit
    vllm = {name: spec for name, spec in MODELS.items() if spec["backend"] == "vllm"}
    assert set(vllm) == {"qwen3-8b"}
    assert len(vllm["qwen3-8b"]["revision"]) == 40 and vllm["qwen3-8b"]["serve_args"] == []

