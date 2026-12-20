"""Ollama model adapter for the SQL agent.

The agent loop in ``src.agent`` talks to the model through a small provider
object. ``OllamaProvider`` only:

* sends the conversation (plus the shared system prompt and tool definitions)
  to a local Ollama server and returns a normalized ``ModelTurn``;
* builds the history entries for the assistant turn and for the tool results.

Tool execution, the guardrails, the SQL-attempt limit, status derivation and
logging all stay in the agent. Most importantly, every ``run_sql`` call is
validated by ``src.guardrails`` before DuckDB runs anything.

Ollama is the only supported backend. No API key is needed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

PROVIDERS = ("ollama",)
DEFAULT_PROVIDER = "ollama"

# --------------------------------------------------------------------------- #
# Shared types and errors
# --------------------------------------------------------------------------- #


class ProviderError(RuntimeError):
    """The model backend failed (unreachable server, unknown model, ...)."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class ModelTurn:
    """One model response, normalized."""

    stop_reason: str  # tool_use | end_turn | max_tokens
    text: str
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]  # history entry to append
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    log_content: list[dict[str, Any]] = field(default_factory=list)


def resolve_provider_name(name: str | None = None) -> str:
    """Explicit name, else $LLM_PROVIDER, else ``ollama``. Only ``ollama`` is accepted."""
    value = (name or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if value not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{value}'. This project only supports 'ollama' "
            "(set LLM_PROVIDER=ollama or remove it)."
        )
    return value


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #

OLLAMA_DEFAULT_MODEL = "qwen3.5:9b"
OLLAMA_DEFAULT_HOST = "http://localhost:11434"
OLLAMA_DEFAULT_NUM_CTX = 16384


def _env_bool(name: str) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def to_ollama_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the agent's tool definitions (name, description, input_schema) to Ollama's format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from an ollama pydantic object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaProvider:
    """Local models through the official ``ollama`` Python client."""

    name = "ollama"

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        host: str | None = None,
        num_ctx: int | None = None,
        think: bool | None = None,
    ) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL
        self.host = host or os.environ.get("OLLAMA_HOST") or OLLAMA_DEFAULT_HOST
        self.num_ctx = num_ctx or int(os.environ.get("OLLAMA_NUM_CTX") or OLLAMA_DEFAULT_NUM_CTX)
        self.think = think if think is not None else _env_bool("OLLAMA_THINK")
        if client is None:
            import ollama

            client = ollama.Client(host=self.host)
        self.client = client
        self._call_counter = 0

    # -- readiness ---------------------------------------------------------

    def check_ready(self) -> str | None:
        """Return None when the server is reachable and the model is pulled, else a reason."""
        try:
            self.client.show(self.model)
        except ConnectionError:
            return (
                f"Cannot reach the Ollama server at {self.host}. Install Ollama from "
                "https://ollama.com/download, start it, or fix OLLAMA_HOST."
            )
        except Exception as exc:  # ollama.ResponseError (e.g. 404 model not found)
            status = getattr(exc, "status_code", None)
            if status == 404 or "not found" in str(exc).lower():
                return f"Ollama model '{self.model}' is not available on {self.host}. Run: ollama pull {self.model}"
            return f"Ollama error for model '{self.model}': {exc}"
        return None

    # -- conversation ------------------------------------------------------

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def create(self, messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]]) -> ModelTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            # Ollama takes the system prompt as the first message; it is not
            # stored in the agent's history so reset() stays provider-agnostic.
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": to_ollama_tools(tools),
            "options": {"num_ctx": self.num_ctx},
        }
        if self.think is not None:
            kwargs["think"] = self.think
        try:
            response = self.client.chat(**kwargs)
        except ConnectionError as exc:
            raise ProviderError(f"Cannot reach the Ollama server at {self.host}: {exc}") from exc
        except Exception as exc:  # ollama.ResponseError / RequestError
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc

        message = _get(response, "message")
        content = (_get(message, "content") or "").strip()
        thinking = _get(message, "thinking") or ""
        raw_calls = _get(message, "tool_calls") or []

        calls: list[ToolCall] = []
        history_calls: list[dict[str, Any]] = []
        for raw in raw_calls:
            fn = _get(raw, "function")
            name = _get(fn, "name") or ""
            args = _get(fn, "arguments")
            if isinstance(args, str):  # some models return a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            if hasattr(args, "items") and not isinstance(args, dict):
                args = dict(args)
            self._call_counter += 1
            calls.append(ToolCall(id=f"ollama_call_{self._call_counter}", name=name, input=args))
            history_calls.append({"function": {"name": name, "arguments": args}})

        done_reason = _get(response, "done_reason")
        if calls:
            stop_reason = "tool_use"
        elif done_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if history_calls:
            assistant["tool_calls"] = history_calls

        log_content: list[dict[str, Any]] = []
        if thinking:
            log_content.append({"type": "thinking", "chars": len(thinking)})
        if content:
            log_content.append({"type": "text", "text": content})
        log_content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]

        return ModelTurn(
            stop_reason=stop_reason,
            text=content,
            tool_calls=calls,
            assistant_message=assistant,
            model=_get(response, "model") or self.model,
            input_tokens=_get(response, "prompt_eval_count") or 0,
            output_tokens=_get(response, "eval_count") or 0,
            log_content=log_content,
        )

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict[str, Any]]:
        # Ollama has no tool-call ids or is_error flag: one "tool" message per
        # result, in call order. Errors are explicit in the JSON payload
        # ({"ok": false, "error": ...}).
        return [{"role": "tool", "tool_name": call.name, "content": payload} for call, payload, _ in results]


def make_provider(
    name: str | None = None,
    *,
    client: Any | None = None,
    model: str | None = None,
    host: str | None = None,
) -> OllamaProvider:
    """Build the model provider. ``name`` is validated (only ``ollama`` exists)."""
    resolve_provider_name(name)
    return OllamaProvider(client=client, model=model, host=host)
