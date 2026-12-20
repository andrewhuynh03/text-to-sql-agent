"""Offline tests for the Ollama provider, using a fake Ollama client.

The fake (``tests/ollama_fakes.py``) returns the real ``ollama`` response
types (ChatResponse / Message / ToolCall), so parsing is exercised exactly as
with a live server, but no Ollama server or model download is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import ollama
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.providers as providers  # noqa: E402
from src.agent import MAX_SQL_ATTEMPTS, SYSTEM_PROMPT, JsonlLogger, SQLAgent  # noqa: E402
from src.db import DataCatalog  # noqa: E402
from src.providers import OllamaProvider, resolve_provider_name, to_ollama_tools  # noqa: E402
from ollama_fakes import FakeOllamaClient, call, reply, tool_messages  # noqa: E402

# --------------------------------------------------------------------------- #
# Fixtures (synthetic data, no sample-dataset names)
# --------------------------------------------------------------------------- #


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
    provider = OllamaProvider(client=client, model="qwen-test", host="http://fake:11434", num_ctx=8192)
    return SQLAgent(catalog, provider=provider, logger=JsonlLogger(tmp_path / "ollama.jsonl"), **kw)


# --------------------------------------------------------------------------- #
# Loop behaviour
# --------------------------------------------------------------------------- #


def test_happy_path(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("list_tables", {})]),
        reply(calls=[call("get_table_schema", {"table_name": table})]),
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) AS n FROM "{table}"'})]),
        reply("There are 100 rows."),
    ])
    agent = make_agent(catalog, client, tmp_path)
    result = agent.ask("How many rows?")

    assert agent.provider_name == "ollama" and agent.model == "qwen-test"
    assert result.status == "success" and result.answer == "There are 100 rows."
    assert result.api_turns == 4 and result.tool_calls == 3 and result.retries == 0
    assert result.input_tokens == 480 and result.output_tokens == 120 and result.total_tokens == 600
    assert result.final_sql.upper().endswith("LIMIT 50")

    first = client.calls[0]
    assert first["model"] == "qwen-test"
    assert first["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert first["options"] == {"num_ctx": 8192}
    assert [t["function"]["name"] for t in first["tools"]] == ["list_tables", "get_table_schema", "run_sql"]
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in first["tools"])

    # Tool results go back as role=tool messages, named, in call order.
    [listed] = tool_messages(client.calls[1])
    assert listed["tool_name"] == "list_tables"
    assert json.loads(listed["content"])["tables"][0]["table"] == table
    [ran] = tool_messages(client.calls[3])
    payload = json.loads(ran["content"])
    assert payload["ok"] and payload["rows"] == [[100]] and "execution_ms" in payload
    assert payload["attempts_remaining"] == MAX_SQL_ATTEMPTS - 1

    # The assistant tool-call turn is replayed in history.
    assistant = client.calls[1]["messages"][-2]
    assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["function"]["name"] == "list_tables"


def test_exact_duckdb_error_fed_back_and_self_corrects(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT missing_col FROM "{table}"'})]),
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) FROM "{table}"'})]),
        reply("Fixed: 100."),
    ])
    result = make_agent(catalog, client, tmp_path).ask("count")

    [err] = tool_messages(client.calls[1])
    payload = json.loads(err["content"])
    assert payload["ok"] is False and payload["error_type"] == "duckdb"
    assert "missing_col" in payload["error"] and "Binder" in payload["error"]
    assert result.sql_attempts[0].error == payload["error"]
    assert result.status == "success" and result.retries == 1


@pytest.mark.parametrize(
    "sql, guardrail_type",
    [
        ('DROP TABLE "{t}"', "non_select_statement"),
        ('DELETE FROM "{t}"', "non_select_statement"),
        ("SELECT * FROM read_csv('/etc/passwd')", "dangerous_function"),
        ("SELECT * FROM glob('**/*')", "dangerous_function"),
        ("ATTACH 'x.db' AS x", "non_select_statement"),
        ('SELECT 1; DROP TABLE "{t}"', "multiple_statements"),
    ],
)
def test_ollama_sql_goes_through_guardrails(catalog, table, tmp_path, sql, guardrail_type):
    sql = sql.replace("{t}", table)
    client = FakeOllamaClient([reply(calls=[call("run_sql", {"sql": sql})]), reply("I can't do that.")])
    before = catalog.fingerprint()
    result = make_agent(catalog, client, tmp_path).ask("attack")

    attempt = result.sql_attempts[0]
    assert attempt.allowed is False and attempt.executed is False
    assert attempt.guardrail_type == guardrail_type
    payload = json.loads(tool_messages(client.calls[1])[0]["content"])
    assert payload["error_type"] == "guardrail" and payload["guardrail_type"] == guardrail_type
    assert result.status == "blocked"
    assert catalog.fingerprint() == before


def test_three_attempt_limit_applies_to_ollama(catalog, table, tmp_path):
    bad = {"sql": f'SELECT nope FROM "{table}"'}
    client = FakeOllamaClient(
        [reply(calls=[call("run_sql", bad)]) for _ in range(3)]
        + [reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) FROM "{table}"'})]), reply("Failed.")]
    )
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert sum(a.executed for a in result.sql_attempts) == MAX_SQL_ATTEMPTS
    assert result.sql_attempts[-1].error_type == "attempt_limit" and not result.sql_attempts[-1].executed
    assert json.loads(tool_messages(client.calls[4])[0]["content"])["attempts_remaining"] == 0
    assert result.status == "failed"


def test_parallel_tool_calls_return_one_tool_message_each(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("list_tables", {}), call("get_table_schema", {"table_name": table})]),
        reply("ok"),
    ])
    make_agent(catalog, client, tmp_path).ask("q")
    assert [m["tool_name"] for m in tool_messages(client.calls[1])] == ["list_tables", "get_table_schema"]


def test_plain_dict_response_with_string_arguments_is_parsed(catalog, table, tmp_path):
    # The ollama pydantic types always give dict arguments; this covers plain
    # dict-shaped responses whose arguments arrive as a JSON string.
    raw = json.dumps({"sql": f'SELECT COUNT(*) FROM "{table}"'})
    dict_reply = {
        "model": "m", "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5,
        "message": {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "run_sql", "arguments": raw}}]},
    }
    client = FakeOllamaClient([dict_reply, reply("100")])
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "success" and result.sql_attempts[0].success


def test_wrong_argument_name_does_not_consume_an_attempt(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"query": f'SELECT COUNT(*) FROM "{table}"'})]),
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) FROM "{table}"'})]),
        reply("100"),
    ])
    result = make_agent(catalog, client, tmp_path).ask("q")
    payload = json.loads(tool_messages(client.calls[1])[0]["content"])
    assert payload["error_type"] == "invalid_tool_input" and "'sql'" in payload["error"]
    assert len(result.sql_attempts) == 1 and result.sql_attempts[0].attempt == 1
    assert result.status == "success"


def test_length_stop_is_reported_as_truncation(catalog, tmp_path):
    client = FakeOllamaClient([reply("partial ans", done_reason="length")])
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "error" and "max_tokens" in result.error


def test_server_errors_become_error_status_not_crash(catalog, tmp_path):
    client = FakeOllamaClient(chat_exc=ConnectionError("Failed to connect to Ollama."))
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "error" and "Cannot reach the Ollama server" in result.error

    client = FakeOllamaClient(chat_exc=ollama.ResponseError("model 'qwen-test' not found", 404))
    result = make_agent(catalog, client, tmp_path).ask("q")
    assert result.status == "error" and "not found" in result.error


def test_jsonl_log_records_provider_tokens_and_guardrails(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) FROM "{table}"'})], thinking="hmm"),
        reply("100"),
    ])
    agent = make_agent(catalog, client, tmp_path)
    agent.ask("count")
    records = [json.loads(l) for l in (tmp_path / "ollama.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["provider"] == "ollama" and r["model"] == "qwen-test" for r in records)
    responses = [r for r in records if r["event_type"] == "model_response"]
    assert responses[0]["input_tokens"] == 120 and responses[0]["output_tokens"] == 30
    assert "latency_ms" in responses[0] and {"type": "thinking", "chars": 3} in responses[0]["content"]
    sql_event = next(r for r in records if r["event_type"] == "tool_call")
    assert sql_event["guardrail_decision"]["allowed"] is True and sql_event["attempt_number"] == 1
    assert records[-1]["event_type"] == "final_answer" and records[-1]["final_status"] == "success"


# --------------------------------------------------------------------------- #
# Provider configuration and readiness
# --------------------------------------------------------------------------- #


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "env-model:1b")
    monkeypatch.setenv("OLLAMA_HOST", "http://example:1234")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("OLLAMA_THINK", "false")
    p = OllamaProvider(client=FakeOllamaClient())
    assert (p.model, p.host, p.num_ctx, p.think) == ("env-model:1b", "http://example:1234", 4096, False)


def test_defaults(monkeypatch):
    for var in ("OLLAMA_MODEL", "OLLAMA_HOST", "OLLAMA_NUM_CTX", "OLLAMA_THINK"):
        monkeypatch.delenv(var, raising=False)
    p = OllamaProvider(client=FakeOllamaClient())
    assert p.model == "qwen3.5:9b" and p.host == "http://localhost:11434" and p.think is None


def test_think_flag_passed_only_when_set(catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_THINK", "true")
    client = FakeOllamaClient([reply("hi")])
    p = OllamaProvider(client=client, model="m")
    SQLAgent(catalog, provider=p, logger=JsonlLogger(tmp_path / "l.jsonl")).ask("q")
    assert client.calls[0]["think"] is True
    monkeypatch.delenv("OLLAMA_THINK")
    client2 = FakeOllamaClient([reply("hi")])
    SQLAgent(catalog, provider=OllamaProvider(client=client2, model="m"), logger=JsonlLogger(tmp_path / "l.jsonl")).ask("q")
    assert "think" not in client2.calls[0]


def test_check_ready():
    assert OllamaProvider(client=FakeOllamaClient(), model="m").check_ready() is None
    down = OllamaProvider(client=FakeOllamaClient(show_exc=ConnectionError("x")), model="m", host="http://h:1")
    assert "Cannot reach the Ollama server at http://h:1" in down.check_ready()
    missing = OllamaProvider(client=FakeOllamaClient(show_exc=ollama.ResponseError("model not found", 404)), model="m")
    assert "ollama pull m" in missing.check_ready()


def test_resolve_provider_name_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert resolve_provider_name() == "ollama"  # no LLM_PROVIDER needed
    monkeypatch.setenv("LLM_PROVIDER", "Ollama")
    assert resolve_provider_name() == "ollama"
    monkeypatch.setenv("LLM_PROVIDER", "")
    assert resolve_provider_name() == "ollama"


@pytest.mark.parametrize("name", ["anthropic", "openai", "gpt"])
def test_unknown_providers_are_rejected(monkeypatch, name):
    with pytest.raises(ValueError, match="Use 'groq', 'ollama' or 'local'"):
        resolve_provider_name(name)
    monkeypatch.setenv("LLM_PROVIDER", name)
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        resolve_provider_name()


def test_make_provider_builds_ollama_with_default_model(monkeypatch):
    for var in ("LLM_PROVIDER", "OLLAMA_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(var, raising=False)
    p = providers.make_provider(client=FakeOllamaClient())
    assert isinstance(p, OllamaProvider) and p.name == "ollama"
    assert p.model == "qwen3.5:9b" and p.host == "http://localhost:11434"
    assert providers.make_provider("ollama", client=FakeOllamaClient(), model="m").model == "m"
    assert isinstance(providers.make_provider("local", client=FakeOllamaClient()), OllamaProvider)
    assert not hasattr(providers, "AnthropicProvider")


def test_tool_conversion_preserves_schemas():
    from src.agent import TOOLS

    converted = to_ollama_tools(TOOLS)
    assert [c["function"]["parameters"] for c in converted] == [t["input_schema"] for t in TOOLS]


# --------------------------------------------------------------------------- #
# CLI and evaluator wiring
# --------------------------------------------------------------------------- #


def _patch_provider(monkeypatch, client):
    def fake_make_provider(name=None, **kw):
        providers.resolve_provider_name(name)
        return OllamaProvider(client=client, model=kw.get("model") or "qwen-test")

    monkeypatch.setattr(providers, "make_provider", fake_make_provider)


def test_cli_ollama_question(catalog, table, tmp_path, monkeypatch, capsys):
    import main as cli
    import src.agent as agent_mod

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(agent_mod, "LOG_DIR", tmp_path / "logs")
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) AS n FROM "{table}"'})]),
        reply("100 rows."),
    ])
    _patch_provider(monkeypatch, client)
    code = cli.main(["--provider", "ollama", "--data", str(catalog.data_path), "-q", "count", "-v"])
    out = capsys.readouterr().out
    assert code == 0
    assert "provider ollama" in out and "100 rows." in out and "status=success" in out


def test_cli_ollama_reports_unready_server(catalog, monkeypatch, capsys):
    import main as cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    _patch_provider(monkeypatch, FakeOllamaClient(show_exc=ollama.ResponseError("model not found", 404)))
    code = cli.main(["--provider", "ollama", "--data", str(catalog.data_path), "-q", "x"])
    assert code == 3 and "ollama pull" in capsys.readouterr().err


def test_cli_list_tables_needs_no_server(catalog, monkeypatch, capsys):
    import main as cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    assert cli.main(["--provider", "ollama", "--list-tables", "--data", str(catalog.data_path)]) == 0
    assert "Provider: ollama" in capsys.readouterr().out


def test_eval_reports_not_run_when_ollama_unready(catalog, tmp_path, monkeypatch):
    import run_eval as ev

    monkeypatch.setattr(ev, "load_dotenv", lambda *a, **k: None)
    _patch_provider(monkeypatch, FakeOllamaClient(show_exc=ConnectionError("down")))
    out = tmp_path / "out"
    code = ev.main(["--data", str(catalog.data_path), "--output-dir", str(out), "--provider", "ollama"])
    report = json.loads(next(out.glob("eval-*.json")).read_text(encoding="utf-8"))
    assert code == 2 and report["provider"] == "ollama"
    assert report["agent_benchmark"]["status"] == "NOT RUN"
    assert "Cannot reach the Ollama server" in report["agent_benchmark"]["reason"]
    assert report["results"]["analytical_accuracy"] == "N/A"


# --------------------------------------------------------------------------- #
# Empty final answers (seen live with a local reasoning model)
# --------------------------------------------------------------------------- #


def test_empty_final_answer_triggers_one_nudge(catalog, table, tmp_path):
    from src.agent import FINAL_ANSWER_NUDGE

    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) AS n FROM "{table}"'})]),
        reply("", thinking="The answer is 100 rows."),  # answer hidden in thinking only
        reply("There are 100 rows."),
    ])
    result = make_agent(catalog, client, tmp_path).ask("count")
    assert result.answer == "There are 100 rows." and result.status == "success"
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": FINAL_ANSWER_NUDGE}
    assert result.error is None


def test_still_empty_after_nudge_shows_labelled_result(catalog, table, tmp_path):
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) AS n FROM "{table}"'})]),
        reply(""),
        reply(""),
    ])
    result = make_agent(catalog, client, tmp_path).ask("count")
    assert len(client.calls) == 3  # exactly one nudge
    assert result.answer.startswith("[agent] The model returned no answer text")
    assert "n\n100" in result.answer and "SQL:" in result.answer
    assert result.status == "success"  # the SQL did succeed
    assert "no answer text" in result.error


def test_cli_defaults_to_ollama_without_provider_flag(catalog, table, tmp_path, monkeypatch, capsys):
    import main as cli
    import src.agent as agent_mod

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(agent_mod, "LOG_DIR", tmp_path / "logs")
    client = FakeOllamaClient([
        reply(calls=[call("run_sql", {"sql": f'SELECT COUNT(*) AS n FROM "{table}"'})]),
        reply("100 rows."),
    ])
    _patch_provider(monkeypatch, client)
    assert cli.main(["--data", str(catalog.data_path), "-q", "count"]) == 0
    assert "provider ollama" in capsys.readouterr().out


def test_cli_rejects_unknown_providers(catalog, monkeypatch, capsys):
    import main as cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["--provider", "anthropic"])
    assert exc.value.code == 2
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert cli.main(["--data", str(catalog.data_path), "-q", "x"]) == 2
    assert "Unknown LLM provider 'anthropic'" in capsys.readouterr().err


def test_cli_accepts_local_alias(catalog, table, tmp_path, monkeypatch, capsys):
    import main as cli
    import src.agent as agent_mod

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(agent_mod, "LOG_DIR", tmp_path / "logs")
    client = FakeOllamaClient([reply("No SQL needed.")])
    _patch_provider(monkeypatch, client)
    cli.main(["--provider", "local", "--data", str(catalog.data_path), "-q", "hi"])
    assert "provider ollama" in capsys.readouterr().out
