"""Scripted fake Ollama client shared by the offline tests.

The fake returns the real ``ollama`` response types (ChatResponse / Message /
ToolCall), so response parsing is exercised exactly as with a live server, but
no Ollama server or model download is needed. It records every request.
"""

from __future__ import annotations

import copy

from ollama._types import ChatResponse, Message


def call(name: str, args):
    return Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=args))


def reply(content: str = "", calls=None, done_reason="stop", prompt_tokens=120, output_tokens=30, thinking=None):
    return ChatResponse(
        model="fake-ollama-model",
        message=Message(role="assistant", content=content, thinking=thinking, tool_calls=calls or None),
        done=True,
        done_reason=done_reason,
        prompt_eval_count=prompt_tokens,
        eval_count=output_tokens,
    )


class FakeOllamaClient:
    def __init__(self, script=None, chat_exc=None, show_exc=None):
        self.script = list(script or [])
        self.calls: list[dict] = []
        self.chat_exc = chat_exc
        self.show_exc = show_exc
        self.shown: list[str] = []

    def chat(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if self.chat_exc is not None:
            raise self.chat_exc
        if not self.script:
            raise AssertionError("fake Ollama client ran out of scripted responses")
        return self.script.pop(0)

    def show(self, model):
        self.shown.append(model)
        if self.show_exc is not None:
            raise self.show_exc
        return {"model": model}


def tool_messages(request: dict) -> list[dict]:
    """Trailing role=tool messages of a recorded chat request."""
    out = []
    for m in reversed(request["messages"]):
        if m["role"] != "tool":
            break
        out.append(m)
    return list(reversed(out))
