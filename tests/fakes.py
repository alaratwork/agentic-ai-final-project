# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - scripted fake chat models that stand in for the llm in tests
# Does: gives tests a chat model that makes set tool calls in turn, then answers, and
#       keeps every history it was shown and every tool it was bound to; also a model
#       that cannot connect, one that never replies, and one that replies once and
#       then hangs
# Does not: hold any tests, or reach ollama or openrouter - test_cache, test_prefill
#       and test_run_experiment import these in place of a real model
# Reasoning: one shared fake keeps whole episodes offline and repeatable (the
#       readme's 393 tests need no network). the two slow models exist because
#       a stuck request (error, retried) and a runaway reply (timeout, kept as model
#       behavior) must end differently, and only a model that hangs on cue shows both.

# imports start
from __future__ import annotations

import asyncio

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
# imports end


# useful functions start

class ScriptedModel(BaseChatModel):
    """fake model: makes the scripted tool calls in turn, then answers; records what it saw"""
    calls: list = Field(default_factory=list)   # [(tool name, args), ...]
    answer: str = "FINAL: 1"
    seen: list = Field(default_factory=list)    # messages at each model call
    bound: list = Field(default_factory=list)   # (name, description) of bound tools
    response_metadata: dict = Field(default_factory=dict)  # attached to every reply

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        # bind - keep each tool's name and description, so a test can check the order
        # and the text the model was shown; returns itself so the script carries over
        self.bound[:] = [(t.name, t.description) for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # script - reply n makes scripted call n, then the answer comes; every reply
        # carries token usage and response_metadata, which the runner reads for
        # tokens, cost and finish reasons
        turn = len(self.seen)
        self.seen.append(list(messages))
        usage = {"input_tokens": 100 + turn, "output_tokens": 10, "total_tokens": 110 + turn}
        if turn < len(self.calls):
            name, args = self.calls[turn]
            msg = AIMessage(content="", usage_metadata=usage, response_metadata=dict(self.response_metadata),
                            tool_calls=[{"name": name, "args": args, "id": f"c{turn}", "type": "tool_call"}])
        else:
            msg = AIMessage(content=f"done\n{self.answer}", usage_metadata=usage,
                            response_metadata=dict(self.response_metadata))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class BrokenModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # fail - the provider cannot be reached; the runner must turn the crash into
        # an error record that names the cause
        raise ConnectionError("provider unreachable")


class SlowModel(ScriptedModel):
    """fake model that never finishes its reply in time (a runaway generation)"""
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # hang - not even the first reply comes back, so the episode is a stuck
        # request (error, retried), not model behavior
        await asyncio.sleep(30)
        return self._generate(messages)


class SlowAfterFirstModel(ScriptedModel):
    """fake model whose first reply comes back and whose second never does"""
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # hang - the first reply (a tool call) comes back and the next never does: a
        # runaway generation, which is logged as timeout and not retried
        if self.seen:
            await asyncio.sleep(30)
        return self._generate(messages)

# useful functions end
