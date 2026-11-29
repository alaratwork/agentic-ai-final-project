# file:     tests/fakes.py
# project:  judging a tool by its cover (group 9, tokens)
# course:   agentic ai
# author:   archit gupta
# purpose:  scripted fake chat models that stand in for the llm in tests
# updated:  2026-11-29

from __future__ import annotations

import asyncio

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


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
        self.bound[:] = [(t.name, t.description) for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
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
        raise ConnectionError("provider unreachable")


class SlowModel(ScriptedModel):
    """fake model that never finishes its reply in time (a runaway generation)"""
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(30)
        return self._generate(messages)


class SlowAfterFirstModel(ScriptedModel):
    """fake model whose first reply comes back and whose second never does"""
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.seen:
            await asyncio.sleep(30)
        return self._generate(messages)
