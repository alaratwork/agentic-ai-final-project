# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# MODEL layer - builds a chat model by short name (ollama or openrouter), with fixed settings
# Does: maps each short name to its backend, model id, snapshot, pinned provider and
#       reasoning effort; builds the chat model with the fixed decoding, output cap, seed,
#       timeout and retries; and says what the log records about each model
# Does not: cache replies or count spend - cache.py and budget.py wrap the model it
#       builds - and never prints or logs the openrouter key
# Reasoning: decoding is held fixed across every condition and model (fp2 4.2), and each
#       paid model is pinned to one provider with no fallbacks, so serving cannot change
#       between cells. the model list lives here, next to the code that builds each model,
#       not in a config file, and every record logs the settings actually used.

# imports start
from __future__ import annotations

import os
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# vllm - fp4's open-weight models on the course gpu allocation (ncsa delta) run behind
# vllm's openai-compatible server; the job script sets VLLM_BASE_URL, VLLM_VERSION and
# GPU_NAME (configs/delta/vllm_job.sbatch)
VLLM_URL = "http://localhost:8000/v1"

# decoding - held fixed across every condition and model (fp2 4.2)
DECODING = {"temperature": 0.5, "top_p": 1.0}
# cap - most output tokens one reply may have. added 2026-11-29 (phase 9) after a
# phi-4-mini reply ran for 9+ minutes and stalled a run; normal replies are < 300
MAX_OUTPUT_TOKENS = 1024
# cap - openrouter counts reasoning tokens toward the cap, so the paid models get
# more room; it still bounds a runaway reply (phase 11). the vllm models get the same
OPENROUTER_MAX_OUTPUT_TOKENS = 4096
# requests - per-request timeout and retries on rate limits, 5xx and dropped
# connections (the openai client backs off between tries); after that the
# episode becomes a record with status "error"
REQUEST_TIMEOUT_S = 60
MAX_RETRIES = 3

# models - short name -> backend settings
# phi4-mini runs as phi4-mini-tools: same weights, corrected tool template
# (see configs/ollama/phi4-mini-tools.Modelfile for why and how to build it).
# openrouter: ids checked on openrouter's public model list on 2026-11-29.
# "snapshot" is the dated model the id resolves to (fp2 named
# deepseek-v4-flash-20260423, which is now requested as deepseek/deepseek-v4-flash).
# one provider is pinned per model with no fallbacks, and it must support every
# parameter we send (tools, temperature, top_p, max_tokens, seed, reasoning).
# deepinfra serves all three at standard precision, so the provider is constant.
# phi4-mini's context went from 8192 to 16384 tokens for fp4 (2026-12-04), as headroom:
# a 50-tool prompt measured about 4,300 tokens per call, and ollama cuts a prompt that does
# not fit without an error (runner.overflowed detects that).
# vllm models (fp4): the hugging face id, the revision (commit) the server loads (a run is
# refused without one), the tool-call parser vllm needs for the model's format, extra
# request fields, and extra `vllm serve` flags (serve_args) from vllm's own serving notes.
# revision pinned on 2026-12-04 (apache-2.0, no access request); qwen3-8b runs with thinking
# off. gpt-oss-120b and mistral-small-3.2 were vllm models too until 2026-12-13, when they
# moved to openrouter (see below); their revisions and serve flags are in docs/progress.md.
# mistral-small-3.2 is the third model from another family (gemma and llama need a manual
# access approval); mistral suggests temperature 0.15, but fp2 fixes 0.5 for every model.
MODELS = {
    "phi4-mini": {"backend": "ollama", "model": "phi4-mini-tools:latest", "num_ctx": 16384,
                  "build": "ollama create phi4-mini-tools -f configs/ollama/phi4-mini-tools.Modelfile"},
    "deepseek-v4-flash": {"backend": "openrouter", "model": "deepseek/deepseek-v4-flash",
                          "snapshot": "deepseek/deepseek-v4-flash-20260423",
                          "provider": "deepinfra/fp8", "reasoning_effort": None},
    "qwen3.8-27b": {"backend": "openrouter", "model": "qwen/qwen3.8-27b",
                    "snapshot": "qwen/qwen3.8-27b-20260814",
                    "provider": "deepinfra/fp8", "reasoning_effort": "low"},
    "gpt-oss-20b": {"backend": "openrouter", "model": "openai/gpt-oss-20b",
                    "snapshot": "openai/gpt-oss-20b",
                    "provider": "deepinfra/bf16", "reasoning_effort": "low"},
    "qwen3-8b": {"backend": "vllm", "model": "Qwen/Qwen3-8B",
                 "revision": "b968826d9c46dd6066d109eabc6255188de91218",
                 "tool_parser": "hermes", "dtype": "bfloat16", "reasoning_effort": None,
                 "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                 "serve_args": [], "weights_ignore": []},
    # openrouter fallback (2026-12-13): the gpu login stopped working, so the other fp4
    # models run on openrouter, pinned to deepinfra like the three above. gpt-oss-120b
    # uses gpt-oss-20b's provider and effort. qwen3-8b has no openrouter provider, so
    # qwen3-14b takes its place, with thinking off as qwen3-8b had ("reasoning" is sent
    # as is). mistral's provider takes no reasoning field, so none is sent
    "gpt-oss-120b": {"backend": "openrouter", "model": "openai/gpt-oss-120b",
                     "snapshot": "openai/gpt-oss-120b",
                     "provider": "deepinfra/bf16", "reasoning_effort": "low"},
    "mistral-small-3.2": {"backend": "openrouter", "model": "mistralai/mistral-small-3.2-24b-instruct",
                          "snapshot": "mistralai/mistral-small-3.2-24b-instruct-2506",
                          "provider": "deepinfra/fp8", "reasoning_effort": None},
    "qwen3-14b": {"backend": "openrouter", "model": "qwen/qwen3-14b",
                  "snapshot": "qwen/qwen3-14b-04-28",
                  "provider": "deepinfra/fp8", "reasoning_effort": None,
                  "reasoning": {"enabled": False}},
}


class OpenRouterChat(ChatOpenAI):
    """chatopenai pointed at openrouter; also keeps openrouter's "provider" field,
    which says which upstream served the reply (chatopenai drops it)."""

    def _create_chat_result(self, response, generation_info=None):
        # keep - the upstream name goes into response_metadata, where the logger reads it
        # as returned_provider, so every record shows whether the pin held
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation in result.generations:
            generation.message.response_metadata["provider"] = data.get("provider")
        return result


def provider_routing(spec: dict) -> dict:
    # pin - exactly one provider, no fallbacks, every parameter honored (fp2 4.2)
    return {"order": [spec["provider"]], "allow_fallbacks": False, "require_parameters": True}


def openrouter_body(spec: dict) -> dict:
    # body - openrouter-only request fields. max_tokens goes here because
    # chatopenai would send max_completion_tokens, which gpt-oss's providers
    # do not list, so require_parameters would rule them out
    body = {"provider": provider_routing(spec), "usage": {"include": True},
            "max_tokens": OPENROUTER_MAX_OUTPUT_TOKENS}
    if spec.get("reasoning_effort"):
        body["reasoning"] = {"effort": spec["reasoning_effort"]}
    elif spec.get("reasoning") is not None:
        body["reasoning"] = spec["reasoning"]
    return body


def openrouter_kwargs(spec: dict, seed: int) -> dict:
    # settings - what openrouterchat gets (the key is added separately)
    return {"model": spec["model"], "base_url": OPENROUTER_URL, "seed": seed,
            "timeout": REQUEST_TIMEOUT_S, "max_retries": MAX_RETRIES,
            "extra_body": openrouter_body(spec), **DECODING}


def openrouter_key() -> str:
    # key - from .env (git-ignored); never printed or logged
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env", override=False)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; add it to .env (see example.env)")
    return key


def vllm_body(spec: dict) -> dict:
    # body - vllm request fields: the output cap, the model's extra fields and its
    # reasoning effort when it has one
    body = {"max_tokens": OPENROUTER_MAX_OUTPUT_TOKENS, **spec.get("extra_body", {})}
    if spec.get("reasoning_effort"):
        body["reasoning_effort"] = spec["reasoning_effort"]
    return body


def vllm_kwargs(spec: dict, seed: int) -> dict:
    # settings - what chatopenai gets for a vllm server; it needs no real key
    return {"model": spec["model"], "base_url": os.environ.get("VLLM_BASE_URL", VLLM_URL),
            "api_key": "EMPTY", "seed": seed, "timeout": REQUEST_TIMEOUT_S,
            "max_retries": MAX_RETRIES, "extra_body": vllm_body(spec), **DECODING}


def model_info(name: str) -> dict:
    # describe - what the log records about a model; for ollama also the
    # exact digest and quantization of the local build
    spec = MODELS[name]
    if spec["backend"] == "vllm":
        # vllm - the exact weights (id and revision), how calls are parsed, and where it ran
        return {"model": name, "provider": "vllm", "backend_model": spec["model"],
                "settings": {**DECODING, "max_output_tokens": OPENROUTER_MAX_OUTPUT_TOKENS,
                             "revision": spec["revision"], "tool_parser": spec["tool_parser"],
                             "dtype": spec["dtype"], "reasoning_effort": spec.get("reasoning_effort"),
                             "extra_body": spec.get("extra_body") or None,
                             "serve_args": spec.get("serve_args") or None,
                             "vllm_version": os.environ.get("VLLM_VERSION"),
                             "gpu": os.environ.get("GPU_NAME")}}
    if spec["backend"] == "openrouter":
        # openrouter - the pinned provider, the snapshot and the reasoning effort; a
        # model's own reasoning field (qwen3-14b) is added only when it has one, so the
        # earlier models' settings, and their cache keys, stay as they were
        settings = {**DECODING, "max_output_tokens": OPENROUTER_MAX_OUTPUT_TOKENS,
                    "snapshot": spec["snapshot"], "provider_routing": provider_routing(spec),
                    "reasoning_effort": spec.get("reasoning_effort")}
        if spec.get("reasoning") is not None:
            settings["reasoning"] = spec["reasoning"]
        return {"model": name, "provider": "openrouter", "backend_model": spec["model"],
                "settings": settings}
    info = {"model": name, "provider": spec["backend"], "backend_model": spec["model"],
            "settings": {**DECODING, "max_output_tokens": MAX_OUTPUT_TOKENS,
                         "num_ctx": spec.get("num_ctx")}}
    if spec["backend"] == "ollama":
        import ollama  # import - only for local models
        local = {m.model: m for m in ollama.list().models}
        if spec["model"] in local:
            entry = local[spec["model"]]
            info["settings"] |= {"digest": entry.digest,
                                 "quantization": entry.details.quantization_level}
    return info


def ollama_kwargs(spec: dict, seed: int) -> dict:
    # settings - what chatollama gets; num_predict is ollama's name for the output cap
    return {"model": spec["model"], "seed": seed, "num_ctx": spec["num_ctx"],
            "num_predict": MAX_OUTPUT_TOKENS, **DECODING}


def get_chat_model(name: str, seed: int = 0) -> BaseChatModel:
    # look up - fail loudly on a name we have not configured
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'; known: {sorted(MODELS)}")
    spec = MODELS[name]
    if spec["backend"] == "ollama":
        # build - seed makes a rerun of the same episode repeatable;
        # num_ctx is set so ollama's default context size cannot drift
        try:
            return ChatOllama(**ollama_kwargs(spec, seed), validate_model_on_init=True)
        except Exception as exc:
            # explain - a missing local model is a setup step, not a bug
            raise RuntimeError(f"ollama model '{spec['model']}' is not available ({exc}). "
                               f"is ollama running? build it with: {spec['build']}") from exc
    if spec["backend"] == "openrouter":
        return OpenRouterChat(**openrouter_kwargs(spec, seed), api_key=openrouter_key())
    if spec["backend"] == "vllm":
        # pin - without a revision the record could not say which weights answered
        if not spec.get("revision"):
            raise RuntimeError(f"'{name}' has no pinned revision; set MODELS['{name}']['revision'] "
                               "to the hugging face commit the server loads")
        return ChatOpenAI(**vllm_kwargs(spec, seed))
    raise ValueError(f"unsupported backend '{spec['backend']}' for '{name}'")

# useful functions end
