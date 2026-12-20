"""Offline tests for the agent loop using a scripted fake Anthropic client.

No network access or API key is needed. The fake client returns pre-scripted
responses and records every request, so we can check exactly what the loop
sends back to Claude (tool results, exact errors) and what it logs.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import (  # noqa: E402
    MAX_SQL_ATTEMPTS,
    REFUSAL_FALLBACK_BETA,
    JsonlLogger,
    MissingCredentialsError,
    SQLAgent,
    redact,
)
from src.db import DataCatalog  # noqa: E402

# --------------------------------------------------------------------------- #
# Fake client helpers
# --------------------------------------------------------------------------- #

_ids = iter(range(1, 10_000))


def text(t: str):
    return SimpleNamespace(type="text", text=t)


def tool(name: str, **inp):
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=inp)


def resp(*blocks, stop="tool_use", in_tok=100, out_tok=20):
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop,
        stop_details=None,
        model="fake-model",
        usage=SimpleNamespace(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


class _Messages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        self.owner.calls.append(copy.deepcopy({k: v for k, v in kwargs.items() if k != "messages"}) | {
            "messages": copy.deepcopy(kwargs["messages"])
        })
        if self.owner.raise_exc is not None:
            raise self.owner.raise_exc
        if not self.owner.script:
            raise AssertionError("fake client ran out of scripted responses")
        return self.owner.script.pop(0)


class FakeClient:
    def __init__(self, script=None, raise_exc=None):
        self.script = list(script or [])
        self.calls: list[dict] = []
        self.raise_exc = raise_exc
        self.messages = _Messages(self)
        self.beta = SimpleNamespace(messages=_Messages(self))


def tool_results_in(call: dict) -> list[dict]:
    """tool_result blocks from the last user message of a recorded request."""
    last = call["messages"][-1]
    assert last["role"] == "user"
    return [b for b in last["content"] if b["type"] == "tool_result"]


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
    return SQLAgent(catalog, client=client, model="fake-model", effort="low",
                    logger=JsonlLogger(log_path), provider="anthropic", **kw)


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_happy_path_discovers_inspects_queries_and_answers(catalog, table, log_path):
    client = FakeClient([
        resp(tool("list_tables")),
        resp(tool("get_table_schema", table_name=table)),
        resp(tool("run_sql", sql=f'SELECT COUNT(*) AS n FROM "{table}"')),
        resp(text("There are 100 rows."), stop="end_turn"),
    ])
    agent = make_agent(catalog, client, log_path)
    result = agent.ask("How many rows?")

    assert result.status == "success"
    assert result.answer == "There are 100 rows."
    assert result.api_turns == 4 and result.tool_calls == 3
    assert len(result.sql_attempts) == 1 and result.retries == 0
    assert result.final_sql.upper().endswith("LIMIT 50")
    assert result.input_tokens == 400 and result.output_tokens == 80 and result.total_tokens == 480

    # list_tables result handed back to Claude
    listed = json.loads(tool_results_in(client.calls[1])[0]["content"])
    assert [t["table"] for t in listed["tables"]] == [table]
    # run_sql result includes rows, normalized SQL and timing
    run = json.loads(tool_results_in(client.calls[3])[0]["content"])
    assert run["ok"] and run["rows"] == [[100]] and run["row_count"] == 1
    assert "normalized_sql" in run and "execution_ms" in run
    assert run["attempts_remaining"] == MAX_SQL_ATTEMPTS - 1


def test_request_shape(catalog, log_path):
    client = FakeClient([resp(text("hi"), stop="end_turn")])
    make_agent(catalog, client, log_path, refusal_fallback=True).ask("hello")
    call = client.calls[0]
    assert call["model"] == "fake-model"
    assert call["tool_choice"] == {"type": "auto"}  # forced tool choice is not used
    assert call["output_config"] == {"effort": "low"}
    assert "thinking" not in call
    assert call["betas"] == [REFUSAL_FALLBACK_BETA] and call["fallbacks"] == "default"
    assert {t["name"] for t in call["tools"]} == {"list_tables", "get_table_schema", "run_sql"}


def test_fallback_can_be_disabled_uses_plain_messages_api(catalog, log_path):
    client = FakeClient([resp(text("hi"), stop="end_turn")])
    make_agent(catalog, client, log_path, refusal_fallback=False).ask("hello")
    assert "betas" not in client.calls[0] and "fallbacks" not in client.calls[0]


def test_duckdb_error_fed_back_verbatim_then_self_corrects(catalog, table, log_path):
    client = FakeClient([
        resp(tool("run_sql", sql=f'SELECT no_such_column FROM "{table}"')),
        resp(tool("run_sql", sql=f'SELECT COUNT(*) FROM "{table}"')),
        resp(text("Fixed: 100 rows."), stop="end_turn"),
    ])
    result = make_agent(catalog, client, log_path).ask("count?")

    err_block = tool_results_in(client.calls[1])[0]
    assert err_block["is_error"] is True
    payload = json.loads(err_block["content"])
    assert payload["error_type"] == "duckdb"
    assert "no_such_column" in payload["error"] and "Binder" in payload["error"]
    assert payload["attempts_remaining"] == MAX_SQL_ATTEMPTS - 1

    assert result.status == "success"
    assert result.retries == 1
    assert [a.success for a in result.sql_attempts] == [False, True]
    assert result.sql_attempts[0].error == payload["error"]


def test_guardrail_rejection_is_not_executed_and_reported(catalog, table, log_path):
    client = FakeClient([
        resp(tool("run_sql", sql=f'DROP TABLE "{table}"')),
        resp(text("I can only run read-only queries."), stop="end_turn"),
    ])
    result = make_agent(catalog, client, log_path).ask(f"drop {table}")

    payload = json.loads(tool_results_in(client.calls[1])[0]["content"])
    assert payload["error_type"] == "guardrail"
    assert payload["guardrail_type"] == "non_select_statement"
    assert result.status == "blocked"
    assert result.sql_attempts[0].executed is False
    assert table in catalog.table_names()  # still there
    assert catalog.list_tables()[0]["row_count"] == 100


def test_file_reader_attempt_is_blocked(catalog, log_path):
    client = FakeClient([
        resp(tool("run_sql", sql="SELECT * FROM read_csv('/etc/passwd')")),
        resp(text("Not allowed."), stop="end_turn"),
    ])
    result = make_agent(catalog, client, log_path).ask("read a file")
    assert result.status == "blocked"
    assert result.sql_attempts[0].guardrail_type == "dangerous_function"


def test_sql_attempts_capped_at_three(catalog, table, log_path):
    bad = f'SELECT missing FROM "{table}"'
    client = FakeClient([
        resp(tool("run_sql", sql=bad)),
        resp(tool("run_sql", sql=bad)),
        resp(tool("run_sql", sql=bad)),
        resp(tool("run_sql", sql=f'SELECT COUNT(*) FROM "{table}"')),  # 4th: must not run
        resp(text("I could not complete this: column 'missing' does not exist."), stop="end_turn"),
    ])
    result = make_agent(catalog, client, log_path).ask("q")

    assert len(result.sql_attempts) == 4
    fourth = result.sql_attempts[3]
    assert fourth.error_type == "attempt_limit" and fourth.executed is False
    payload = json.loads(tool_results_in(client.calls[4])[0]["content"])
    assert payload["error_type"] == "attempt_limit" and payload["attempts_remaining"] == 0
    assert sum(a.executed for a in result.sql_attempts) == MAX_SQL_ATTEMPTS
    assert result.status == "failed"  # never claims success


def test_attempt_counter_resets_per_question(catalog, table, log_path):
    ok_sql = f'SELECT COUNT(*) FROM "{table}"'
    script = []
    for _ in range(2):
        script += [resp(tool("run_sql", sql=ok_sql)), resp(tool("run_sql", sql=ok_sql)),
                   resp(tool("run_sql", sql=ok_sql)), resp(text("done"), stop="end_turn")]
    agent = make_agent(catalog, FakeClient(script), log_path)
    r1, r2 = agent.ask("first"), agent.ask("second")
    assert all(a.success for a in r1.sql_attempts + r2.sql_attempts)
    assert r2.question_number == 2


def test_parallel_tool_calls_return_results_in_one_message(catalog, table, log_path):
    a, b = tool("list_tables"), tool("get_table_schema", table_name=table)
    client = FakeClient([resp(a, b), resp(text("ok"), stop="end_turn")])
    make_agent(catalog, client, log_path).ask("q")
    results = tool_results_in(client.calls[1])
    assert [r["tool_use_id"] for r in results] == [a.id, b.id]


def test_unknown_table_schema_is_error_result(catalog, log_path):
    client = FakeClient([resp(tool("get_table_schema", table_name="ghost")),
                         resp(text("no such table"), stop="end_turn")])
    make_agent(catalog, client, log_path).ask("q")
    block = tool_results_in(client.calls[1])[0]
    assert block["is_error"] and "Unknown table 'ghost'" in block["content"]


def test_unknown_tool_is_error_result(catalog, log_path):
    client = FakeClient([resp(tool("shell", cmd="ls")), resp(text("ok"), stop="end_turn")])
    make_agent(catalog, client, log_path).ask("q")
    assert tool_results_in(client.calls[1])[0]["is_error"]


def test_refusal_status(catalog, log_path):
    client = FakeClient([resp(stop="refusal")])
    assert make_agent(catalog, client, log_path).ask("q").status == "refused"


def test_max_turns_guard(catalog, log_path):
    client = FakeClient([resp(tool("list_tables")) for _ in range(5)])
    result = make_agent(catalog, client, log_path, max_api_turns=3).ask("q")
    assert result.status == "error" and result.api_turns == 3 and "3 model turns" in result.error


def test_missing_credentials_raises_clear_error(catalog, log_path):
    exc = TypeError("Could not resolve authentication method. Expected one of api_key ...")
    with pytest.raises(MissingCredentialsError, match="ANTHROPIC_API_KEY"):
        make_agent(catalog, FakeClient(raise_exc=exc), log_path).ask("q")


def test_jsonl_log_contains_required_fields(catalog, table, log_path):
    client = FakeClient([
        resp(tool("run_sql", sql=f'SELECT nope FROM "{table}"')),
        resp(tool("run_sql", sql=f'SELECT COUNT(*) FROM "{table}"')),
        resp(text("100"), stop="end_turn"),
    ])
    agent = make_agent(catalog, client, log_path)
    agent.ask("count rows")
    records = read_log(log_path)

    for r in records:
        assert {"timestamp", "session_id", "model", "event_type"} <= set(r)
        assert r["session_id"] == agent.session_id
    types = [r["event_type"] for r in records]
    assert types[0] == "session_start" and types[1] == "user_question" and types[-1] == "final_answer"

    responses = [r for r in records if r["event_type"] == "model_response"]
    assert {"turn", "latency_ms", "input_tokens", "output_tokens", "total_tokens"} <= set(responses[0])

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


def test_logs_never_contain_api_keys(catalog, log_path, monkeypatch):
    secret = "sk-ant-api03-" + "x" * 40
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    client = FakeClient([resp(text("ok"), stop="end_turn")])
    make_agent(catalog, client, log_path).ask(f"my key is {secret}, api_key={secret}")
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
    client = FakeClient([
        resp(tool("run_sql", sql=f'SELECT region, SUM(amount) AS total FROM "{table}" GROUP BY region')),
        resp(text("r0 leads."), stop="end_turn"),
    ])
    result = make_agent(catalog, client, log_path).ask("Total amount by region?")
    assert result.status == "success"
    assert any(a.success and a.executed for a in result.sql_attempts)
    assert read_log(log_path)[-1]["final_status"] == "success"


def test_status_answer_without_sql_is_not_success(catalog, table, log_path):
    client = FakeClient([
        resp(tool("list_tables")),
        resp(tool("get_table_schema", table_name=table)),
        resp(text("The top region is r1 with about 2,500."), stop="end_turn"),  # never ran SQL
    ])
    result = make_agent(catalog, client, log_path).ask("Which region has the highest total amount?")
    assert result.status == "no_sql"
    assert result.status != "success" and result.final_sql is None
    assert result.sql_attempts == []
    assert read_log(log_path)[-1]["final_status"] == "no_sql"


def test_status_answer_with_no_tools_at_all_is_not_success(catalog, log_path):
    client = FakeClient([resp(text("Probably 42."), stop="end_turn")])
    assert make_agent(catalog, client, log_path).ask("How many rows?").status == "no_sql"


def test_status_guardrail_rejected_sql_is_blocked_not_success(catalog, table, log_path):
    client = FakeClient([
        resp(tool("run_sql", sql=f'DELETE FROM "{table}"')),
        resp(text("Done, rows deleted."), stop="end_turn"),  # prose claims success
    ])
    result = make_agent(catalog, client, log_path).ask("Remove all rows")
    assert result.status == "blocked"
    assert result.sql_attempts[0].allowed is False and result.sql_attempts[0].executed is False
    assert catalog.list_tables()[0]["row_count"] == 100
