"""Offline tests for the agent loop, driven by a scripted fake Ollama client.

No network access or Ollama server is needed. The fake client
(``tests/ollama_fakes.py``) returns pre-scripted real ``ollama`` response
objects and records every request, so we can check exactly what the loop sends
back to the model (tool results, exact errors) and what it logs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ollama_fakes import FakeOllamaClient, call, reply, tool_messages  # noqa: E402
from src.agent import MAX_SQL_ATTEMPTS, JsonlLogger, SQLAgent, redact  # noqa: E402
from src.db import DataCatalog  # noqa: E402
from src.providers import OllamaProvider  # noqa: E402

# --------------------------------------------------------------------------- #
# Fixtures (synthetic data; no sample-dataset names)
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


@pytest.fixture()
def log_path(tmp_path):
    return tmp_path / "logs" / "test.jsonl"


def make_agent(catalog, client, log_path, **kw):
    provider = OllamaProvider(client=client, model="fake-model", host="http://fake:11434")
    return SQLAgent(catalog, provider=provider, logger=JsonlLogger(log_path), **kw)


def run_sql(sql: str):
    return reply(calls=[call("run_sql", {"sql": sql})])


def payload_of(request: dict, index: int = 0) -> dict:
    """JSON payload of the index-th trailing tool message in a recorded request."""
    return json.loads(tool_messages(request)[index]["content"])


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- #
# Loop behaviour
# --------------------------------------------------------------------------- #


def test_happy_path_discovers_inspects_queries_and_answers(catalog, table, log_path):
    client = FakeOllamaClient([
        reply(calls=[call("list_tables", {})]),
        reply(calls=[call("get_table_schema", {"table_name": table})]),
        run_sql(f'SELECT COUNT(*) AS n FROM "{table}"'),
        reply("There are 100 rows."),
    ])
    result = make_agent(catalog, client, log_path).ask("How many rows?")

    assert result.status == "success"
    assert result.answer == "There are 100 rows."
    assert result.api_turns == 4 and result.tool_calls == 3
    assert len(result.sql_attempts) == 1 and result.retries == 0
    assert result.final_sql.upper().endswith("LIMIT 50")
    assert result.input_tokens == 480 and result.output_tokens == 120 and result.total_tokens == 600

    listed = payload_of(client.calls[1])
    assert [t["table"] for t in listed["tables"]] == [table]
    run = payload_of(client.calls[3])
    assert run["ok"] and run["rows"] == [[100]] and run["row_count"] == 1
    assert "normalized_sql" in run and "execution_ms" in run
    assert run["attempts_remaining"] == MAX_SQL_ATTEMPTS - 1


def test_duckdb_error_fed_back_verbatim_then_self_corrects(catalog, table, log_path):
    client = FakeOllamaClient([
        run_sql(f'SELECT no_such_column FROM "{table}"'),
        run_sql(f'SELECT COUNT(*) FROM "{table}"'),
        reply("Fixed: 100 rows."),
    ])
    result = make_agent(catalog, client, log_path).ask("count?")

    payload = payload_of(client.calls[1])
    assert payload["ok"] is False and payload["error_type"] == "duckdb"
    assert "no_such_column" in payload["error"] and "Binder" in payload["error"]
    assert payload["attempts_remaining"] == MAX_SQL_ATTEMPTS - 1

    assert result.status == "success"
    assert result.retries == 1
    assert [a.success for a in result.sql_attempts] == [False, True]
    assert result.sql_attempts[0].error == payload["error"]


def test_guardrail_rejection_is_not_executed_and_reported(catalog, table, log_path):
    client = FakeOllamaClient([run_sql(f'DROP TABLE "{table}"'), reply("I can only run read-only queries.")])
    result = make_agent(catalog, client, log_path).ask(f"drop {table}")

    payload = payload_of(client.calls[1])
    assert payload["error_type"] == "guardrail"
    assert payload["guardrail_type"] == "non_select_statement"
    assert result.status == "blocked"
    assert result.sql_attempts[0].executed is False
    assert table in catalog.table_names()  # still there
    assert catalog.list_tables()[0]["row_count"] == 100


def test_file_reader_attempt_is_blocked(catalog, log_path):
    client = FakeOllamaClient([run_sql("SELECT * FROM read_csv('/etc/passwd')"), reply("Not allowed.")])
    result = make_agent(catalog, client, log_path).ask("read a file")
    assert result.status == "blocked"
    assert result.sql_attempts[0].guardrail_type == "dangerous_function"


def test_sql_attempts_capped_at_three(catalog, table, log_path):
    bad = f'SELECT missing FROM "{table}"'
    client = FakeOllamaClient([
        run_sql(bad),
        run_sql(bad),
        run_sql(bad),
        run_sql(f'SELECT COUNT(*) FROM "{table}"'),  # 4th: must not run
        reply("I could not complete this: column 'missing' does not exist."),
    ])
    result = make_agent(catalog, client, log_path).ask("q")

    assert len(result.sql_attempts) == 4
    fourth = result.sql_attempts[3]
    assert fourth.error_type == "attempt_limit" and fourth.executed is False
    payload = payload_of(client.calls[4])
    assert payload["error_type"] == "attempt_limit" and payload["attempts_remaining"] == 0
    assert sum(a.executed for a in result.sql_attempts) == MAX_SQL_ATTEMPTS
    assert result.status == "failed"  # never claims success


def test_attempt_counter_resets_per_question(catalog, table, log_path):
    ok_sql = f'SELECT COUNT(*) FROM "{table}"'
    script = []
    for _ in range(2):
        script += [run_sql(ok_sql), run_sql(ok_sql), run_sql(ok_sql), reply("done")]
    agent = make_agent(catalog, FakeOllamaClient(script), log_path)
    r1, r2 = agent.ask("first"), agent.ask("second")
    assert all(a.success for a in r1.sql_attempts + r2.sql_attempts)
    assert r2.question_number == 2


def test_parallel_tool_calls_return_results_in_call_order(catalog, table, log_path):
    client = FakeOllamaClient([
        reply(calls=[call("list_tables", {}), call("get_table_schema", {"table_name": table})]),
        reply("ok"),
    ])
    make_agent(catalog, client, log_path).ask("q")
    assert [m["tool_name"] for m in tool_messages(client.calls[1])] == ["list_tables", "get_table_schema"]


def test_unknown_table_schema_is_error_result(catalog, log_path):
    client = FakeOllamaClient([reply(calls=[call("get_table_schema", {"table_name": "ghost"})]), reply("no such table")])
    make_agent(catalog, client, log_path).ask("q")
    assert "Unknown table 'ghost'" in payload_of(client.calls[1])["error"]


def test_unknown_tool_is_error_result(catalog, log_path):
    client = FakeOllamaClient([reply(calls=[call("shell", {"cmd": "ls"})]), reply("ok")])
    make_agent(catalog, client, log_path).ask("q")
    assert "Unknown tool 'shell'" in payload_of(client.calls[1])["error"]


def test_max_turns_guard(catalog, log_path):
    client = FakeOllamaClient([reply(calls=[call("list_tables", {})]) for _ in range(5)])
    result = make_agent(catalog, client, log_path, max_api_turns=3).ask("q")
    assert result.status == "error" and result.api_turns == 3 and "3 model turns" in result.error


def test_server_failure_is_error_status_not_crash(catalog, log_path):
    client = FakeOllamaClient(chat_exc=ConnectionError("connection refused"))
    result = make_agent(catalog, client, log_path).ask("q")
    assert result.status == "error" and "Cannot reach the Ollama server" in result.error
    assert read_log(log_path)[-1]["final_status"] == "error"


# --------------------------------------------------------------------------- #
# Logging and redaction
# --------------------------------------------------------------------------- #


def test_jsonl_log_contains_required_fields(catalog, table, log_path):
    client = FakeOllamaClient([
        run_sql(f'SELECT nope FROM "{table}"'),
        run_sql(f'SELECT COUNT(*) FROM "{table}"'),
        reply("100"),
    ])
    agent = make_agent(catalog, client, log_path)
    agent.ask("count rows")
    records = read_log(log_path)

    for r in records:
        assert {"timestamp", "session_id", "provider", "model", "event_type"} <= set(r)
        assert r["session_id"] == agent.session_id and r["provider"] == "ollama"
    types = [r["event_type"] for r in records]
    assert types[0] == "session_start" and types[1] == "user_question" and types[-1] == "final_answer"

    responses = [r for r in records if r["event_type"] == "model_response"]
    assert {"turn", "latency_ms", "input_tokens", "output_tokens", "total_tokens"} <= set(responses[0])
    assert responses[0]["total_tokens"] == responses[0]["input_tokens"] + responses[0]["output_tokens"]

    sql_events = [r for r in records if r["event_type"] == "tool_call" and r["tool_name"] == "run_sql"]
    assert [e["attempt_number"] for e in sql_events] == [1, 2]
    first, second = sql_events
    assert first["is_error"] and "nope" in first["error"]
    assert first["guardrail_decision"]["allowed"] is True  # valid SQL, failed in DuckDB
    assert second["normalized_sql"].upper().endswith("LIMIT 50")
    assert {"generated_sql", "tool_input", "latency_ms"} <= set(second)

    final = records[-1]
    assert final["final_status"] == "success" and final["retries"] == 1
    assert final["question_number"] == 1 and final["total_tokens"] > 0


def test_logs_never_contain_secrets(catalog, log_path):
    secret = "supersecret" + "x" * 30
    client = FakeOllamaClient([reply("ok")])
    make_agent(catalog, client, log_path).ask(f"api_key={secret} and Authorization: Bearer {secret}")
    content = log_path.read_text(encoding="utf-8")
    assert secret not in content and "[REDACTED]" in content


@pytest.mark.parametrize(
    "raw, leaked",
    [
        ("Authorization: Bearer abc123token", "abc123token"),
        ("api_key=supersecretvalue", "supersecretvalue"),
        ("x-api-key: hunter2hunter2", "hunter2hunter2"),
        ("token sk-ant-abcdefghijklmnop", "sk-ant-abcdefghijklmnop"),
    ],
)
def test_redact_helper(raw, leaked):
    out = json.dumps(redact({"nested": [raw]}))
    assert leaked not in out and "[REDACTED]" in out


# --------------------------------------------------------------------------- #
# Regression: success requires a successful run_sql call
# --------------------------------------------------------------------------- #


def test_status_success_requires_successful_sql(catalog, table, log_path):
    client = FakeOllamaClient([
        run_sql(f'SELECT region, SUM(amount) AS total FROM "{table}" GROUP BY region'),
        reply("r0 leads."),
    ])
    result = make_agent(catalog, client, log_path).ask("Total amount by region?")
    assert result.status == "success"
    assert any(a.success and a.executed for a in result.sql_attempts)
    assert read_log(log_path)[-1]["final_status"] == "success"


def test_status_answer_without_sql_is_not_success(catalog, table, log_path):
    client = FakeOllamaClient([
        reply(calls=[call("list_tables", {})]),
        reply(calls=[call("get_table_schema", {"table_name": table})]),
        reply("The top region is r1 with about 2,500."),  # never ran SQL
    ])
    result = make_agent(catalog, client, log_path).ask("Which region has the highest total amount?")
    assert result.status == "no_sql"
    assert result.status != "success" and result.final_sql is None
    assert result.sql_attempts == []
    assert read_log(log_path)[-1]["final_status"] == "no_sql"


def test_status_answer_with_no_tools_at_all_is_not_success(catalog, log_path):
    client = FakeOllamaClient([reply("Probably 42.")])
    assert make_agent(catalog, client, log_path).ask("How many rows?").status == "no_sql"


def test_status_guardrail_rejected_sql_is_blocked_not_success(catalog, table, log_path):
    client = FakeOllamaClient([
        run_sql(f'DELETE FROM "{table}"'),
        reply("Done, rows deleted."),  # prose claims success
    ])
    result = make_agent(catalog, client, log_path).ask("Remove all rows")
    assert result.status == "blocked"
    assert result.sql_attempts[0].allowed is False and result.sql_attempts[0].executed is False
    assert catalog.list_tables()[0]["row_count"] == 100
