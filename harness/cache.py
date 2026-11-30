# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# MODEL layer - response cache: the same request to the same model returns the saved reply
# Does: wraps the chat model for one episode, keys each request on who answers (model,
#       provider, settings, seed), the bound tools and the message history, and returns
#       the saved reply or asks the real model and saves its reply; counts hits, misses
#       and new provider spend
# Does not: decide when a run stops - budget.py does, from the spend counted here - and
#       never saves or reuses a reply the provider cut off (finish_reason "error")
# Reasoning: a replay of the 80-episode dev run took all 125 model calls from the cache
#       and gave identical records (phase 9). cut-off replies are kept out because a rerun
#       of the 3 qwen replies broken off in the pilot would otherwise replay the fragment.
#
# fp2 4.3: "every model response is cached under a key of model, provider,
# message-history hash, and seed". so a crashed batch resumes without paying
# twice, and grading or metric fixes rerun without new api calls. ollama reruns
# are not bit-reproducible, so exact replays come only from here.
#
# the key also holds the settings and the bound tools (names, descriptions,
# schemas): the description is the manipulated variable, so two cells that
# send the same messages with different descriptions must not share a reply.
# one json file per reply under cache/<model>/ (git-ignored).

# imports start
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, message_to_dict, messages_from_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

from harness.budget import message_cost
# imports end


# useful functions start

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "cache"


def provider_error(reply: AIMessage) -> bool:
    # broken - the provider ended this reply with an error; it is never saved, and an
    # old saved copy is never reused, so a retry asks the provider again
    return (reply.response_metadata or {}).get("finish_reason") == "error"


def message_key(message: BaseMessage) -> dict:
    # seen - what the model is shown: role, text, tool calls, tool results;
    # not ids of runs, timestamps or provider metadata
    calls = getattr(message, "tool_calls", None) or []
    return {"type": message.type, "content": message.content,
            "tool_calls": [{"name": c["name"], "args": c["args"], "id": c.get("id")} for c in calls],
            "tool_call_id": getattr(message, "tool_call_id", None),
            "status": getattr(message, "status", None)}


def cache_key(base: dict, tools: list[dict], messages: list[BaseMessage]) -> str:
    # hash - json with sorted keys, so the same request always gives the same key,
    # whatever order its dicts were built in
    payload = {"base": base, "tools": tools, "messages": [message_key(m) for m in messages]}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class ResponseCache:
    """saved replies on disk, one json file per key."""

    def __init__(self, root: Path = CACHE_DIR):
        self.root = Path(root)

    def path(self, model: str, key: str) -> Path:
        # path - one folder per model, split by the key's first two characters so no
        # single folder ends up holding every reply
        return self.root / model.replace("/", "_") / key[:2] / f"{key}.json"

    def get(self, model: str, key: str) -> AIMessage | None:
        # load - None when nothing is saved, and the caller then asks the real model
        path = self.path(model, key)
        if not path.exists():
            return None
        return messages_from_dict([json.loads(path.read_text(encoding="utf-8"))["message"]])[0]

    def put(self, model: str, key: str, message: AIMessage) -> None:
        path = self.path(model, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # atomic - write a temp file, then rename, so a crash or a parallel
        # worker never leaves half a file behind
        tmp = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"message": message_to_dict(message)}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)


class CachedChatModel(BaseChatModel):
    """wraps a chat model; answers from the cache when it can, else asks and saves.
    one instance per episode, so its stats are that episode's."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any                                  # the real chat model
    store: Any                                  # a ResponseCache
    key_base: dict                              # model, provider, settings, seed
    bound_model: Any = None                     # inner with the tools bound
    tool_specs: list = Field(default_factory=list)
    stats: dict = Field(default_factory=lambda: {"hits": 0, "misses": 0, "new_cost": 0.0,
                                                 "unknown_cost": 0})

    @property
    def _llm_type(self) -> str:
        return "cached"

    def bind_tools(self, tools, **kwargs):
        # bind - same tools for the real model and for the key; stats stay shared
        return self.model_copy(update={"bound_model": self.inner.bind_tools(tools, **kwargs),
                                       "tool_specs": [convert_to_openai_tool(t) for t in tools]})

    def _key(self, messages: list[BaseMessage]) -> str:
        # key - the bound tools go in too, so two descriptions never share a reply
        return cache_key(self.key_base, self.tool_specs, messages)

    def _saved(self, key: str) -> AIMessage | None:
        # hit - a saved reply the provider broke off counts as a miss, so it is asked again
        reply = self.store.get(self.key_base["model"], key)
        if reply is None or provider_error(reply):
            return None
        self.stats["hits"] += 1
        return reply

    def _save(self, key: str, reply: AIMessage) -> None:
        # new - count it and its provider cost, then keep it for next time (unless broken)
        self.stats["misses"] += 1
        cost = message_cost(reply, self.key_base["provider"])
        if cost is None:
            self.stats["unknown_cost"] += 1
        else:
            self.stats["new_cost"] += cost
        if not provider_error(reply):
            self.store.put(self.key_base["model"], key, reply)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # sync - the path .invoke() takes (the cache tests use it); same lookup as below
        key = self._key(messages)
        reply = self._saved(key)
        if reply is None:
            reply = (self.bound_model or self.inner).invoke(messages)
            self._save(key, reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # async - the agent loop's path; a hit never reaches the provider, so it costs nothing
        key = self._key(messages)
        reply = self._saved(key)
        if reply is None:
            reply = await (self.bound_model or self.inner).ainvoke(messages)
            self._save(key, reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

# useful functions end
