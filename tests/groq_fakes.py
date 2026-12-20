"""Scripted fake Groq client shared by the offline tests.

Responses are the real ``groq`` SDK types (``ChatCompletion`` and friends) and
errors are the real SDK exception classes, so parsing and error mapping are
exercised exactly as with the live API. No key, network or Groq account needed.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import groq
import httpx
from groq.types.chat import ChatCompletion

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
FAKE_KEY = "gsk_FAKEtestKEY0123456789abcdefABCDEF"  # not a real key


def completion(
    content: str | None = "",
    calls: list[tuple[str, str, object]] | None = None,
    finish_reason: str | None = None,
    prompt_tokens: int = 200,
    completion_tokens: int = 40,
    model: str = "llama-3.3-70b-versatile",
) -> ChatCompletion:
    """Build a ChatCompletion. ``calls`` are (id, name, arguments); dict arguments are JSON-encoded."""
    tool_calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
        }
        for call_id, name, args in (calls or [])
    ]
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop"),
                    "message": message,
                    "logprobs": None,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


def status_error(cls: type, status: int, message: str) -> Exception:
    request = httpx.Request("POST", CHAT_URL)
    response = httpx.Response(status, request=request, json={"error": {"message": message}})
    return cls(message, response=response, body={"error": {"message": message}})


def rate_limit_error(message: str = "Rate limit reached for model. Please try again in 7.5s.") -> Exception:
    return status_error(groq.RateLimitError, 429, message)


def timeout_error() -> Exception:
    return groq.APITimeoutError(request=httpx.Request("POST", CHAT_URL))


def connection_error() -> Exception:
    return groq.APIConnectionError(request=httpx.Request("POST", CHAT_URL))


class FakeGroqClient:
    """Mimics ``groq.Groq``: ``chat.completions.create``, ``models.list`` and ``models.retrieve``.

    ``model_ids`` is the catalog ``models.list`` returns. Like the live API,
    ``models.retrieve`` 404s for ids containing a slash (the SDK percent-encodes
    them into the URL path), which is why the provider must not rely on it.
    """

    DEFAULT_MODEL_IDS = ("llama-3.3-70b-versatile", "openai/gpt-oss-20b", "m")

    def __init__(self, script=None, models_exc: Exception | None = None, model_ids=DEFAULT_MODEL_IDS):
        self.script = list(script or [])  # ChatCompletion objects or exceptions to raise
        self.calls: list[dict] = []
        self.retrieved: list[str] = []
        self.models_exc = models_exc
        self.model_ids = list(model_ids)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=self._list, retrieve=self._retrieve)

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self.script:
            raise AssertionError("fake Groq client ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _list(self):
        if self.models_exc is not None:
            raise self.models_exc
        return SimpleNamespace(object="list", data=[SimpleNamespace(id=i) for i in self.model_ids])

    def _retrieve(self, model):
        self.retrieved.append(model)
        if self.models_exc is not None:
            raise self.models_exc
        if "/" in model or model not in self.model_ids:
            raise status_error(groq.NotFoundError, 404, f"The model `{model}` does not exist")
        return {"id": model}


def tool_messages(request: dict) -> list[dict]:
    """Trailing role=tool messages of a recorded request."""
    out = []
    for m in reversed(request["messages"]):
        if m["role"] != "tool":
            break
        out.append(m)
    return list(reversed(out))
