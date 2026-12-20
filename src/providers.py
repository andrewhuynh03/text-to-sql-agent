"""Model adapters (Groq Cloud and local Ollama) and the provider router.

The agent loop in ``src.agent`` talks to the model through a small provider
object. A provider only:

* sends the conversation (plus the shared system prompt and tool definitions)
  to its backend and returns a normalized ``ModelTurn``;
* builds the history entries for the assistant turn and for the tool results.

Tool execution, the guardrails, the SQL-attempt limit, status derivation and
logging all stay in the agent, which is shared by every provider. The model
only *proposes* tool calls; the application executes them, and every
``run_sql`` call is validated by ``src.guardrails`` before DuckDB runs anything.

Routing (``resolve_provider_name``):

1. an explicit CLI/UI choice wins;
2. then ``LLM_PROVIDER``;
3. otherwise Groq when ``GROQ_API_KEY`` is set, else local Ollama.

Secrets are read from environment variables first, then from an optional
mapping such as Streamlit's ``st.secrets`` (see ``get_setting``). Nothing here
fails at import time when the Groq key or the ``groq`` package is missing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

PROVIDERS = ("groq", "ollama")
PROVIDER_ALIASES = {"local": "ollama"}
LOCAL_PROVIDER = "ollama"
# Kept for callers that want the no-key default; routing may pick Groq instead.
DEFAULT_PROVIDER = LOCAL_PROVIDER

# Values that are clearly template placeholders, never real keys.
_PLACEHOLDER_KEYS = {"your_key_here", "your_real_key", "changeme", "xxx"}

# --------------------------------------------------------------------------- #
# Settings and secrets
# --------------------------------------------------------------------------- #


def get_setting(name: str, secrets: Mapping[str, Any] | None = None) -> str:
    """Return a setting from the environment, else from ``secrets``, else ``""``.

    ``secrets`` is any mapping-like object (for example the app's safe wrapper
    around ``st.secrets``). Lookup errors from it are swallowed, so a missing
    ``secrets.toml`` never raises.
    """
    value = os.environ.get(name)
    if value is not None and value.strip():
        return value.strip()
    if secrets is not None:
        try:
            value = secrets.get(name)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def groq_api_key(secrets: Mapping[str, Any] | None = None) -> str:
    """The configured Groq key, or ``""`` when absent or a template placeholder."""
    key = get_setting("GROQ_API_KEY", secrets)
    if key.lower() in _PLACEHOLDER_KEYS or key.lower().startswith("your_"):
        return ""
    return key


def has_groq_key(secrets: Mapping[str, Any] | None = None) -> bool:
    return bool(groq_api_key(secrets))


# --------------------------------------------------------------------------- #
# Shared types and errors
# --------------------------------------------------------------------------- #


class ProviderError(RuntimeError):
    """The model backend failed (unreachable server, unknown model, ...).

    ``kind`` is a short machine-readable category the UI uses to pick a
    friendly hint: rate_limit, auth, timeout, connection, model, server,
    bad_request, missing_key or unknown.
    """

    def __init__(self, message: str, kind: str = "unknown") -> None:
        super().__init__(message)
        self.kind = kind


class MissingGroqKeyError(ProviderError):
    """Groq was selected but no GROQ_API_KEY is configured."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or GROQ_KEY_MISSING_MESSAGE, kind="missing_key")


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


def normalize_provider_name(value: str) -> str:
    """Map a provider name or alias to ``groq`` / ``ollama``; raise on anything else."""
    cleaned = (value or "").strip().lower()
    cleaned = PROVIDER_ALIASES.get(cleaned, cleaned)
    if cleaned not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{cleaned[:40]}'. Use 'groq', 'ollama' or 'local' "
            "(set LLM_PROVIDER accordingly or remove it)."
        )
    return cleaned


def resolve_provider_name(name: str | None = None, secrets: Mapping[str, Any] | None = None) -> str:
    """Pick the provider: explicit choice, then LLM_PROVIDER, then Groq if a key exists, else local."""
    if name and name.strip():
        return normalize_provider_name(name)
    configured = get_setting("LLM_PROVIDER", secrets)
    if configured:
        return normalize_provider_name(configured)
    return "groq" if has_groq_key(secrets) else LOCAL_PROVIDER


def to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the agent's tool definitions (name, description, input_schema) to
    the OpenAI-style function format used by both Ollama and Groq."""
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


def parse_tool_arguments(raw: Any) -> Any:
    """Decode tool-call arguments. Blank means ``{}``; malformed JSON is returned
    as the raw string, which the agent rejects with a clear error result."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if hasattr(raw, "items") and not isinstance(raw, dict):
        return dict(raw)
    return raw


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


to_ollama_tools = to_openai_tools  # same wire format; name kept for callers and tests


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
            raise ProviderError(f"Cannot reach the Ollama server at {self.host}: {exc}", kind="connection") from exc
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


# --------------------------------------------------------------------------- #
# Groq Cloud
# --------------------------------------------------------------------------- #

GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
# Effective API endpoint. The official SDK targets it by default (host
# https://api.groq.com + /openai/v1/...); OpenAI-compatible clients would use it as base_url.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_TIMEOUT_S = 60.0
GROQ_KEY_MISSING_MESSAGE = (
    "Groq key missing: GROQ_API_KEY is not set. Add it to .env for local runs or to "
    "Streamlit secrets for a cloud deployment, or switch to local mode (Ollama)."
)
_GROQ_TOOL_USE_FAILED_RETRIES = 1


def _short(text: Any, limit: int = 300) -> str:
    out = " ".join(str(text).split())
    return out if len(out) <= limit else out[: limit - 3] + "..."


def describe_groq_error(exc: BaseException, model: str) -> ProviderError:
    """Turn a Groq SDK exception into a ProviderError with a friendly, key-free message.

    The SDK's own message is appended (shortened) because it carries useful
    detail such as "try again in 7.5s"; the agent's JSONL logger and the UI
    redact anything key-like on top of that.
    """
    import groq

    detail = _short(getattr(exc, "message", None) or exc)
    if isinstance(exc, groq.RateLimitError):
        return ProviderError(
            "Groq rate limit reached (HTTP 429). Wait a moment and try again, or check your "
            f"plan's quota in the Groq console. Details: {detail}",
            kind="rate_limit",
        )
    if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return ProviderError(
            "Groq rejected the API key (authentication failed). Check GROQ_API_KEY in .env or "
            "Streamlit secrets; the key itself is never shown.",
            kind="auth",
        )
    if isinstance(exc, groq.APITimeoutError):
        return ProviderError("The Groq request timed out. Try again in a moment.", kind="timeout")
    if isinstance(exc, groq.APIConnectionError):
        return ProviderError(
            "Cannot reach the Groq API (network error). Check your internet connection.", kind="connection"
        )
    if isinstance(exc, groq.NotFoundError) or (
        isinstance(exc, groq.BadRequestError) and "model" in detail.lower() and "not" in detail.lower()
    ):
        return ProviderError(
            f"Groq model '{model}' is not available. Check GROQ_MODEL (default {GROQ_DEFAULT_MODEL}). "
            f"Details: {detail}",
            kind="model",
        )
    if isinstance(exc, groq.InternalServerError):
        return ProviderError(f"Groq service error. Try again shortly. Details: {detail}", kind="server")
    if isinstance(exc, groq.APIStatusError):
        return ProviderError(
            f"Groq API error (HTTP {getattr(exc, 'status_code', '?')}): {detail}", kind="bad_request"
        )
    return ProviderError(f"Groq error: {type(exc).__name__}: {detail}")


def _is_tool_use_failed(exc: BaseException) -> bool:
    """Groq returns HTTP 400 ``tool_use_failed`` when the model emits an unparseable tool call."""
    import groq

    return isinstance(exc, groq.BadRequestError) and "tool_use_failed" in str(exc)


class GroqProvider:
    """Groq Cloud through the official ``groq`` Python SDK.

    Groq only generates tool calls; the agent executes them locally. The API key
    is passed straight to the SDK client and never stored on this object,
    logged, or put into prompts.
    """

    name = "groq"

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        api_key: str | None = None,
        secrets: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
    ) -> None:
        self.model = model or get_setting("GROQ_MODEL", secrets) or GROQ_DEFAULT_MODEL
        self.timeout = timeout or GROQ_DEFAULT_TIMEOUT_S
        if client is None:
            key = api_key or groq_api_key(secrets)
            if not key:
                raise MissingGroqKeyError()
            from groq import Groq  # imported lazily: no import-time dependency on the SDK

            client = Groq(api_key=key, timeout=self.timeout, max_retries=max_retries)
        self.client = client

    def __repr__(self) -> str:  # never include the client (it holds the key)
        return f"GroqProvider(model={self.model!r})"

    # -- readiness ---------------------------------------------------------

    def check_ready(self) -> str | None:
        """Return None when the key works and the model exists, else a reason.

        Uses the models list endpoint, which costs no tokens. ``models.retrieve``
        is deliberately avoided: it puts the model id in the URL path, so ids
        containing a slash (``openai/gpt-oss-20b``) are percent-encoded and 404
        even though chat completions accept them.
        """
        try:
            listing = self.client.models.list()
        except Exception as exc:
            return str(describe_groq_error(exc, self.model))
        ids = {_get(m, "id") for m in (_get(listing, "data") or [])}
        if self.model not in ids:
            return (
                f"Groq model '{self.model}' is not available. Check GROQ_MODEL "
                f"(default {GROQ_DEFAULT_MODEL})."
            )
        return None

    # -- conversation ------------------------------------------------------

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def create(self, messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]]) -> ModelTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": to_openai_tools(tools),
            "tool_choice": "auto",
            "temperature": 0,
        }
        attempt = 0
        while True:
            try:
                response = self.client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                if _is_tool_use_failed(exc) and attempt < _GROQ_TOOL_USE_FAILED_RETRIES:
                    attempt += 1  # the model produced a malformed tool call; ask once more
                    continue
                raise describe_groq_error(exc, self.model) from exc

        choices = _get(response, "choices") or []
        if not choices:
            raise ProviderError("Groq returned no choices.", kind="server")
        choice = choices[0]
        message = _get(choice, "message")
        content = (_get(message, "content") or "").strip()
        reasoning = _get(message, "reasoning") or ""
        raw_calls = _get(message, "tool_calls") or []

        calls: list[ToolCall] = []
        history_calls: list[dict[str, Any]] = []
        for i, raw in enumerate(raw_calls):
            fn = _get(raw, "function")
            name = _get(fn, "name") or ""
            raw_args = _get(fn, "arguments")
            call_id = _get(raw, "id") or f"groq_call_{i + 1}"
            calls.append(ToolCall(id=call_id, name=name, input=parse_tool_arguments(raw_args)))
            history_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        # Echo exactly what the model produced back to Groq.
                        "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                    },
                }
            )

        finish = _get(choice, "finish_reason")
        if calls:
            stop_reason = "tool_use"
        elif finish == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        assistant: dict[str, Any] = {"role": "assistant", "content": content or None}
        if history_calls:
            assistant["tool_calls"] = history_calls
        else:
            assistant["content"] = content

        log_content: list[dict[str, Any]] = []
        if reasoning:
            log_content.append({"type": "thinking", "chars": len(reasoning)})
        if content:
            log_content.append({"type": "text", "text": content})
        log_content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]

        usage = _get(response, "usage")
        return ModelTurn(
            stop_reason=stop_reason,
            text=content,
            tool_calls=calls,
            assistant_message=assistant,
            model=_get(response, "model") or self.model,
            input_tokens=_get(usage, "prompt_tokens") or 0,
            output_tokens=_get(usage, "completion_tokens") or 0,
            log_content=log_content,
        )

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict[str, Any]]:
        # OpenAI-compatible format: one "tool" message per call, linked by id.
        # Errors are explicit in the JSON payload ({"ok": false, "error": ...}).
        return [{"role": "tool", "tool_call_id": call.id, "content": payload} for call, payload, _ in results]


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #


def make_provider(
    name: str | None = None,
    *,
    client: Any | None = None,
    model: str | None = None,
    host: str | None = None,
    api_key: str | None = None,
    secrets: Mapping[str, Any] | None = None,
) -> OllamaProvider | GroqProvider:
    """Build the routed provider (see ``resolve_provider_name``).

    Raises ``MissingGroqKeyError`` when Groq is chosen without a key and
    ``ValueError`` for an unknown provider name.
    """
    resolved = resolve_provider_name(name, secrets)
    if resolved == "groq":
        return GroqProvider(client=client, model=model, api_key=api_key, secrets=secrets)
    return OllamaProvider(client=client, model=model, host=host)
