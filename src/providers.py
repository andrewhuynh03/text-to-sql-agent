"""LLM provider adapters for the SQL agent.

The agent loop in ``src.agent`` is provider-agnostic. A provider only:

* sends the conversation (plus the shared system prompt and tool definitions)
  to its model and returns a normalized ``ModelTurn``;
* builds the provider-native history entries for the assistant turn and for
  the tool results.

Tool execution, the guardrails, the SQL-attempt limit, status derivation and
logging all stay in the agent, so every provider is held to the same rules.
Most importantly, every ``run_sql`` call is validated by ``src.guardrails``
before DuckDB runs anything, whichever model wrote the SQL.

Providers:
    anthropic : Anthropic Messages API (``anthropic`` SDK); needs ANTHROPIC_API_KEY.
    ollama    : a local Ollama server (``ollama`` SDK); no API key needed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

PROVIDERS = ("anthropic", "ollama")
DEFAULT_PROVIDER = "anthropic"

# --------------------------------------------------------------------------- #
# Shared types and errors
# --------------------------------------------------------------------------- #


class ProviderError(RuntimeError):
    """The model backend failed (unreachable server, unknown model, API error...)."""


class MissingCredentialsError(ProviderError):
    """Raised when the Anthropic provider has no API key."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class ModelTurn:
    """One model response, normalized across providers."""

    stop_reason: str  # tool_use | end_turn | max_tokens | refusal | pause_turn | other
    text: str
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]  # provider-native history entry to append
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    log_content: list[dict[str, Any]] = field(default_factory=list)
    stop_details: Any = None


def resolve_provider_name(name: str | None = None) -> str:
    """Explicit name, else $LLM_PROVIDER, else the default (anthropic)."""
    value = (name or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if value not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{value}'. Choose one of: {', '.join(PROVIDERS)}.")
    return value


# --------------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------------- #

ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"
ANTHROPIC_DEFAULT_EFFORT = "medium"
ANTHROPIC_MAX_TOKENS = 16000
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
API_KEY_PLACEHOLDER = "your_anthropic_api_key_here"  # value shipped in .env.example

MISSING_CREDENTIALS_MESSAGE = (
    "ANTHROPIC_API_KEY is not set. An Anthropic API key is required for the anthropic "
    "provider. Set it in your environment or in a .env file at the project root "
    "(copy .env.example), or use the local Ollama provider (--provider ollama)."
)


def credentials_available() -> bool:
    """True when a real Anthropic API key is configured (env var or loaded from .env)."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return bool(key) and key != API_KEY_PLACEHOLDER


def _anthropic_block_to_dict(block: Any) -> dict[str, Any]:
    btype = getattr(block, "type", "unknown")
    if btype == "text":
        return {"type": "text", "text": block.text}
    if btype == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return {"type": btype}


class AnthropicProvider:
    """Anthropic Messages API with client-side tools (manual loop, no tool runner)."""

    name = "anthropic"

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        effort: str | None = None,
        refusal_fallback: bool | None = None,
    ) -> None:
        import anthropic

        self._anthropic = anthropic
        self.model = model or os.environ.get("ANTHROPIC_MODEL", ANTHROPIC_DEFAULT_MODEL)
        self.effort = effort or os.environ.get("ANTHROPIC_EFFORT", ANTHROPIC_DEFAULT_EFFORT)
        self.client = client if client is not None else anthropic.Anthropic()
        if refusal_fallback is None:
            refusal_fallback = os.environ.get("AGENT_REFUSAL_FALLBACK", "1").lower() not in {"0", "false", "no"}
        self.refusal_fallback = refusal_fallback

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def create(self, messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]]) -> ModelTurn:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            # The static tool list + system prompt form a stable, cacheable prefix.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": tools,
            "tool_choice": {"type": "auto"},
            "output_config": {"effort": self.effort},
            "messages": messages,
        }
        try:
            if self.refusal_fallback:
                response = self.client.beta.messages.create(
                    betas=[REFUSAL_FALLBACK_BETA], fallbacks="default", **params
                )
            else:
                response = self.client.messages.create(**params)
        except TypeError as exc:
            if "authentication" in str(exc).lower():
                raise MissingCredentialsError(MISSING_CREDENTIALS_MESSAGE) from exc
            raise
        except self._anthropic.APIError as exc:
            raise ProviderError(f"{type(exc).__name__}: {getattr(exc, 'message', str(exc))}") from exc

        usage = getattr(response, "usage", None)
        content = response.content
        return ModelTurn(
            stop_reason=response.stop_reason,
            text="".join(b.text for b in content if getattr(b, "type", "") == "text").strip(),
            tool_calls=[
                ToolCall(id=b.id, name=b.name, input=b.input)
                for b in content
                if getattr(b, "type", "") == "tool_use"
            ],
            # Append the full content unchanged (thinking/fallback blocks included).
            assistant_message={"role": "assistant", "content": content},
            model=getattr(response, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            log_content=[_anthropic_block_to_dict(b) for b in content],
            stop_details=getattr(response, "stop_details", None),
        )

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict[str, Any]]:
        # All results for one assistant turn go back in a single user message.
        return [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": payload, "is_error": is_error}
                    for call, payload, is_error in results
                ],
            }
        ]


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #

OLLAMA_DEFAULT_MODEL = "qwen3.5:4b"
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
    """Convert Anthropic-style tool definitions to Ollama's function-tool format."""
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
    effort = None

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
    effort: str | None = None,
    refusal_fallback: bool | None = None,
) -> AnthropicProvider | OllamaProvider:
    provider = resolve_provider_name(name)
    if provider == "ollama":
        return OllamaProvider(client=client, model=model)
    return AnthropicProvider(client=client, model=model, effort=effort, refusal_fallback=refusal_fallback)
