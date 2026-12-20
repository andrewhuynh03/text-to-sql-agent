"""Offline tests for Groq support and provider routing.

``tests/groq_fakes.py`` returns real ``groq`` SDK types and raises real SDK
exceptions, so parsing and error handling run exactly as with the live API.
No Groq key, network access or account is needed; the conftest blanks any
GROQ_API_KEY from the environment so nothing can reach the real service.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import groq
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.providers as providers  # noqa: E402
from src.agent import MAX_SQL_ATTEMPTS, SYSTEM_PROMPT, TOOLS, JsonlLogger, SQLAgent, redact  # noqa: E402
from src.db import DataCatalog  # noqa: E402
from src.providers import (  # noqa: E402
    GROQ_BASE_URL,
    GROQ_DEFAULT_MODEL,
    GroqProvider,
    MissingGroqKeyError,
    OllamaProvider,
    ProviderError,
    ToolCall,
    describe_groq_error,
    get_setting,
    groq_api_key,
    make_provider,
    resolve_provider_name,
)
from groq_fakes import (  # noqa: E402
    FAKE_KEY,
    FakeGroqClient,
    completion,
    connection_error,
    rate_limit_error,
    status_error,
    timeout_error,
    tool_messages,
)
from ollama_fakes import FakeOllamaClient  # noqa: E402


@pytest.fixture()
def catalog(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "Sales Ledger.csv").write_text(
        "entry_id,region,amount\n" + "".join(f"{i},r{i % 3},{i * 1.5}\n" for i in range(1, 101)),
        encoding="utf-8",
    )
    cat = DataCatalog(data)
    yield cat
    cat.close()


@pytest.fixture()
def table(catalog):
    return catalog.table_names()[0]


def make_agent(catalog, client, tmp_path, **kw):
    provider = GroqProvider(client=client, model="llama-test")
    return SQLAgent(catalog, provider=provider, logger=JsonlLogger(tmp_path / "groq.jsonl"), **kw)


def count_sql(table: str) -> str:
    return f'SELECT COUNT(*) AS n FROM "{table}"'


# --------------------------------------------------------------------------- #
# Provider routing
# --------------------------------------------------------------------------- #


def test_no_key_falls_back_to_local():
    assert resolve_provider_name() == "ollama"


def test_key_in_environment_defaults_to_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    assert resolve_provider_name() == "groq"


def test_llm_provider_beats_key_detection(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert resolve_provider_name() == "ollama"
    monkeypatch.setenv("LLM_PROVIDER", "local")
    assert resolve_provider_name() == "ollama"
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    assert resolve_provider_name() == "groq"  # honoured even without a key (setup error comes later)


def test_explicit_choice_beats_everything(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert resolve_provider_name("ollama") == "ollama"
    assert resolve_provider_name("local") == "ollama"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert resolve_provider_name("groq") == "groq"


def test_placeholder_key_counts_as_missing(monkeypatch):
    for placeholder in ("your_key_here", "your_real_key", "  "):
        monkeypatch.setenv("GROQ_API_KEY", placeholder)
        assert groq_api_key() == "" and resolve_provider_name() == "ollama"


def test_key_detection_through_secrets_mapping():
    secrets = {"GROQ_API_KEY": FAKE_KEY, "GROQ_MODEL": "llama-x"}
    assert resolve_provider_name(None, secrets) == "groq"
    assert get_setting("GROQ_MODEL", secrets) == "llama-x"
    assert resolve_provider_name(None, {"GROQ_API_KEY": FAKE_KEY, "LLM_PROVIDER": "local"}) == "ollama"


def test_environment_takes_precedence_over_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "from-env")
    assert get_setting("GROQ_MODEL", {"GROQ_MODEL": "from-secrets"}) == "from-env"


def test_broken_secrets_source_is_treated_as_unset():
    class Exploding:
        def get(self, key):
            raise FileNotFoundError("no secrets.toml")

    assert get_setting("GROQ_API_KEY", Exploding()) == ""
    assert resolve_provider_name(None, Exploding()) == "ollama"


def test_make_provider_routes(monkeypatch):
    assert isinstance(make_provider(client=FakeOllamaClient()), OllamaProvider)
    assert isinstance(make_provider("groq", client=FakeGroqClient()), GroqProvider)
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    p = make_provider()  # real SDK client, fake key, no network call
    assert isinstance(p, GroqProvider) and p.model == GROQ_DEFAULT_MODEL


def test_groq_selected_without_key_gives_setup_error():
    with pytest.raises(MissingGroqKeyError) as exc:
        make_provider("groq")
    assert exc.value.kind == "missing_key"
    assert "GROQ_API_KEY is not set" in str(exc.value) and "local mode" in str(exc.value)


def test_groq_model_setting(monkeypatch):
    assert GroqProvider(client=FakeGroqClient()).model == "llama-3.3-70b-versatile"
    monkeypatch.setenv("GROQ_MODEL", "llama-other")
    assert GroqProvider(client=FakeGroqClient()).model == "llama-other"
    assert GroqProvider(client=FakeGroqClient(), model="explicit").model == "explicit"


def test_real_sdk_client_uses_groq_endpoint_and_hides_key(monkeypatch):
    p = GroqProvider(api_key=FAKE_KEY)
    assert isinstance(p.client, groq.Groq)
    assert str(p.client.base_url).rstrip("/") + "/openai/v1" == GROQ_BASE_URL
    assert FAKE_KEY not in repr(p)
    assert FAKE_KEY not in json.dumps({k: str(v) for k, v in vars(p).items() if k != "client"})


def test_imports_do_not_need_groq_or_a_key():
    code = (
        "import sys; sys.modules['groq'] = None\n"
        "import src.providers, src.agent, main\n"
        "sys.path.insert(0, 'eval'); import run_eval\n"
        "assert src.providers.resolve_provider_name() == 'ollama'\n"
        "print('ok')"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k not in {"GROQ_API_KEY", "LLM_PROVIDER"}}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


# --------------------------------------------------------------------------- #
# Response and tool-call parsing
# --------------------------------------------------------------------------- #


def test_text_response_is_normalized():
    client = FakeGroqClient([completion("Hello.", prompt_tokens=11, completion_tokens=3)])
    turn = GroqProvider(client=client).create([{"role": "user", "content": "hi"}], "SYS", TOOLS)
    assert turn.stop_reason == "end_turn" and turn.text == "Hello." and turn.tool_calls == []
    assert (turn.input_tokens, turn.output_tokens) == (11, 3)
    assert turn.assistant_message == {"role": "assistant", "content": "Hello."}
    request = client.calls[0]
    assert request["messages"][0] == {"role": "system", "content": "SYS"}
    assert request["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in request["tools"]] == ["list_tables", "get_table_schema", "run_sql"]
    assert request["tools"][2]["function"]["parameters"] == TOOLS[2]["input_schema"]


def test_multiple_tool_calls_are_parsed_with_ids():
    client = FakeGroqClient([
        completion(None, calls=[("call_a", "list_tables", "{}"), ("call_b", "get_table_schema", {"table_name": "t"})])
    ])
    turn = GroqProvider(client=client).create([], "SYS", TOOLS)
    assert turn.stop_reason == "tool_use"
    assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [
        ("call_a", "list_tables", {}),
        ("call_b", "get_table_schema", {"table_name": "t"}),
    ]
    history = turn.assistant_message
    assert history["role"] == "assistant" and history["content"] is None
    assert history["tool_calls"][1] == {
        "id": "call_b", "type": "function",
        "function": {"name": "get_table_schema", "arguments": '{"table_name": "t"}'},
    }


def test_blank_and_malformed_arguments():
    client = FakeGroqClient([completion(calls=[("c1", "list_tables", ""), ("c2", "run_sql", '{"sql": "SELECT 1"')])])
    turn = GroqProvider(client=client).create([], "SYS", TOOLS)
    assert turn.tool_calls[0].input == {}
    assert turn.tool_calls[1].input == '{"sql": "SELECT 1"'  # left raw; the agent rejects it


def test_tool_result_messages_use_tool_call_ids():
    p = GroqProvider(client=FakeGroqClient())
    calls = [ToolCall("call_1", "list_tables", {}), ToolCall("call_2", "run_sql", {"sql": "x"})]
    msgs = p.tool_result_messages([(calls[0], '{"tables": []}', False), (calls[1], '{"ok": false}', True)])
    assert msgs == [
        {"role": "tool", "tool_call_id": "call_1", "content": '{"tables": []}'},
        {"role": "tool", "tool_call_id": "call_2", "content": '{"ok": false}'},
    ]


def test_length_finish_reason_is_truncation(catalog, tmp_path):
    client = FakeGroqClient([completion("partial", finish_reason="length")])
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "error" and "max_tokens" in result.error


# --------------------------------------------------------------------------- #
# Shared agent loop over Groq
# --------------------------------------------------------------------------- #


def test_full_tool_loop_success(catalog, table, tmp_path):
    client = FakeGroqClient([
        completion(calls=[("c1", "list_tables", {})]),
        completion(calls=[("c2", "get_table_schema", {"table_name": table})]),
        completion(calls=[("c3", "run_sql", {"sql": count_sql(table)})]),
        completion("There are 100 rows."),
    ])
    result = make_agent(catalog, client, tmp_path).ask("How many rows?")
    assert result.status == "success" and result.answer == "There are 100 rows."
    assert result.api_turns == 4 and result.tool_calls == 3 and len(result.sql_attempts) == 1
    assert result.input_tokens == 800 and result.output_tokens == 160
    assert result.final_sql.startswith("SELECT COUNT(*)") and "LIMIT" in result.final_sql
    final_request = client.calls[-1]
    assert final_request["messages"][0]["content"] == SYSTEM_PROMPT
    [tool_msg] = tool_messages(final_request)
    assert tool_msg["tool_call_id"] == "c3"
    payload = json.loads(tool_msg["content"])
    assert payload["ok"] is True and payload["rows"] == [[100]]
    # The assistant turn that asked for c3 is in history right before its result.
    assert final_request["messages"][-2]["tool_calls"][0]["id"] == "c3"


def test_parallel_tool_calls_each_get_a_result(catalog, table, tmp_path):
    client = FakeGroqClient([
        completion(calls=[("p1", "list_tables", {}), ("p2", "get_table_schema", {"table_name": table})]),
        completion("Done."),
    ])
    make_agent(catalog, client, tmp_path).ask("q")
    assert [m["tool_call_id"] for m in tool_messages(client.calls[1])] == ["p1", "p2"]


def test_exact_duckdb_error_fed_back_and_self_corrects(catalog, table, tmp_path):
    client = FakeGroqClient([
        completion(calls=[("c1", "run_sql", {"sql": f'SELECT missing_col FROM "{table}"'})]),
        completion(calls=[("c2", "run_sql", {"sql": count_sql(table)})]),
        completion("100 rows."),
    ])
    result = make_agent(catalog, client, tmp_path).ask("q")
    error_payload = json.loads(tool_messages(client.calls[1])[0]["content"])
    assert error_payload["ok"] is False and error_payload["error_type"] == "duckdb"
    assert "missing_col" in error_payload["error"]
    assert result.status == "success" and result.retries == 1


@pytest.mark.parametrize("sql", ["DROP TABLE x", "SELECT * FROM read_csv('/etc/passwd')", "COPY t TO 'x.csv'"])
def test_groq_sql_goes_through_guardrails(catalog, tmp_path, sql):
    client = FakeGroqClient([completion(calls=[("c1", "run_sql", {"sql": sql})]), completion("Refused.")])
    result = make_agent(catalog, client, tmp_path).ask("q")
    payload = json.loads(tool_messages(client.calls[1])[0]["content"])
    assert payload["error_type"] == "guardrail"
    assert result.status == "blocked" and not result.sql_attempts[0].executed


def test_three_attempt_limit_applies_to_groq(catalog, tmp_path):
    bad = [completion(calls=[(f"c{i}", "run_sql", {"sql": "SELECT nope FROM nowhere"})]) for i in range(4)]
    client = FakeGroqClient([*bad, completion("Could not answer.")])
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert sum(a.executed for a in result.sql_attempts) == 0
    assert len(result.sql_attempts) == MAX_SQL_ATTEMPTS + 1
    assert result.sql_attempts[-1].error_type == "attempt_limit"


def test_malformed_arguments_get_exact_feedback_without_using_an_attempt(catalog, table, tmp_path):
    client = FakeGroqClient([
        completion(calls=[("c1", "run_sql", '{"sql": "SELECT 1"')]),
        completion(calls=[("c2", "run_sql", {"sql": count_sql(table)})]),
        completion("100."),
    ])
    result = make_agent(catalog, client, tmp_path).ask("q")
    feedback = json.loads(tool_messages(client.calls[1])[0]["content"])
    assert "not valid JSON" in feedback["error"]
    assert len(result.sql_attempts) == 1 and result.status == "success"


def test_tool_use_failed_is_retried_once(catalog, table, tmp_path):
    failed = status_error(groq.BadRequestError, 400, "tool_use_failed: Failed to call a function.")
    client = FakeGroqClient([failed, completion("Hi.")])
    assert make_agent(catalog, client, tmp_path).ask("q").answer == "Hi."
    client2 = FakeGroqClient([failed, failed])
    result = make_agent(catalog, client2, tmp_path).ask("q")
    assert result.status == "error" and result.error_kind == "bad_request"


# --------------------------------------------------------------------------- #
# Errors: rate limits, auth, timeouts, models
# --------------------------------------------------------------------------- #


def test_rate_limit_becomes_friendly_error_not_crash(catalog, tmp_path):
    client = FakeGroqClient([rate_limit_error()])
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "error" and result.error_kind == "rate_limit"
    assert "rate limit" in result.error.lower() and "quota" in result.error
    assert "try again in 7.5s" in result.error
    events = [json.loads(l) for l in (tmp_path / "groq.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event_type"] == "provider_error" and e["error_kind"] == "rate_limit" for e in events)


@pytest.mark.parametrize(
    "exc, kind, text",
    [
        (status_error(groq.AuthenticationError, 401, "Invalid API Key"), "auth", "authentication failed"),
        (status_error(groq.PermissionDeniedError, 403, "Forbidden"), "auth", "authentication failed"),
        (timeout_error(), "timeout", "timed out"),
        (connection_error(), "connection", "Cannot reach the Groq API"),
        (status_error(groq.NotFoundError, 404, "The model `nope` does not exist"), "model", "is not available"),
        (status_error(groq.BadRequestError, 400, "The model `nope` does not exist or is decommissioned"), "model", "GROQ_MODEL"),
        (status_error(groq.InternalServerError, 503, "Service Unavailable"), "server", "Groq service error"),
        (status_error(groq.UnprocessableEntityError, 422, "bad"), "bad_request", "HTTP 422"),
    ],
)
def test_groq_errors_are_categorized(exc, kind, text):
    err = describe_groq_error(exc, "nope")
    assert isinstance(err, ProviderError) and err.kind == kind and text in str(err)


def test_auth_error_message_never_contains_key():
    err = describe_groq_error(status_error(groq.AuthenticationError, 401, f"Invalid API Key {FAKE_KEY}"), "m")
    assert FAKE_KEY not in str(err)


def test_check_ready():
    assert GroqProvider(client=FakeGroqClient(), model="m").check_ready() is None
    bad = GroqProvider(client=FakeGroqClient(models_exc=status_error(groq.AuthenticationError, 401, "x")))
    assert "authentication failed" in bad.check_ready()
    gone = GroqProvider(client=FakeGroqClient(model_ids=["other"]), model="m")
    assert "Groq model 'm' is not available" in gone.check_ready()


def test_check_ready_accepts_model_id_with_slash(monkeypatch):
    """Regression: ``openai/gpt-oss-20b`` passed the direct SDK chat call but the CLI
    reported it unavailable, because ``models.retrieve`` percent-encodes the slash
    into the URL path and 404s. Readiness must use the model list, and the exact id
    must reach ``chat.completions.create`` on the same client."""
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    client = FakeGroqClient(script=[completion("OK", model="openai/gpt-oss-20b")])
    provider = GroqProvider(client=client)

    assert provider.model == "openai/gpt-oss-20b"
    assert provider.check_ready() is None
    assert client.retrieved == []  # the slash-unsafe endpoint is never used

    turn = provider.create([provider.user_message("hi")], system="s", tools=[])
    assert client.calls[0]["model"] == "openai/gpt-oss-20b"
    assert turn.text == "OK"


# --------------------------------------------------------------------------- #
# Key redaction
# --------------------------------------------------------------------------- #


def test_redact_scrubs_groq_keys():
    for text in (f"key {FAKE_KEY}", f"GROQ_API_KEY={FAKE_KEY}", f"Authorization: Bearer {FAKE_KEY}"):
        assert FAKE_KEY not in redact(text) and "[REDACTED]" in redact(text)
    assert redact({"nested": [f"x {FAKE_KEY}"]}) == {"nested": ["x [REDACTED]"]}


def test_provider_errors_with_keys_are_redacted_in_result_and_log(catalog, tmp_path):
    leaky = status_error(groq.UnprocessableEntityError, 422, f"echo {FAKE_KEY}")
    result = make_agent(catalog, FakeGroqClient([leaky]), tmp_path).ask("q")
    assert FAKE_KEY not in result.error and FAKE_KEY not in result.answer
    assert FAKE_KEY not in (tmp_path / "groq.jsonl").read_text(encoding="utf-8")


def test_jsonl_log_records_groq_provider_and_never_the_key(catalog, table, tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    client = FakeGroqClient([completion(calls=[("c1", "run_sql", {"sql": count_sql(table)})]), completion("100")])
    make_agent(catalog, client, tmp_path).ask("q")
    text = (tmp_path / "groq.jsonl").read_text(encoding="utf-8")
    events = [json.loads(l) for l in text.splitlines()]
    assert {e["provider"] for e in events} == {"groq"}
    assert FAKE_KEY not in text
    assert any(e["event_type"] == "model_response" and e["input_tokens"] == 200 for e in events)


# --------------------------------------------------------------------------- #
# CLI and evaluator wiring
# --------------------------------------------------------------------------- #


def test_cli_groq_without_key_explains_setup_and_local_mode(catalog, monkeypatch, capsys):
    import main as cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    assert cli.main(["--provider", "groq", "--data", str(catalog.data_path), "-q", "x"]) == 2
    err = capsys.readouterr().err
    assert "GROQ_API_KEY is not set" in err and "--provider ollama" in err


def test_cli_groq_question(catalog, table, tmp_path, monkeypatch, capsys):
    import main as cli
    import src.agent as agent_mod

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(agent_mod, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    client = FakeGroqClient([completion(calls=[("c1", "run_sql", {"sql": count_sql(table)})]), completion("100 rows.")])
    real_make = providers.make_provider
    monkeypatch.setattr(providers, "make_provider", lambda name=None, **kw: real_make(name, client=client, **kw))
    code = cli.main(["--data", str(catalog.data_path), "-q", "count"])  # key present: Groq by default
    out = capsys.readouterr().out
    assert code == 0 and "provider groq" in out and "model llama-3.3-70b-versatile" in out
    assert "status=success" in out and FAKE_KEY not in out
