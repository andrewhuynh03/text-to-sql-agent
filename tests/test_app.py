"""Tests for the Streamlit dashboard (app.py) without a browser or live model.

Pure helpers are tested directly. The full page is exercised with Streamlit's
headless ``AppTest`` runner and a scripted fake Ollama provider, so no Ollama
server or model download is needed. Synthetic data only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
import src.agent as agent_mod  # noqa: E402
import src.providers as providers  # noqa: E402
from src.agent import AgentResult, SqlAttempt  # noqa: E402
from src.db import DataCatalog  # noqa: E402
from src.providers import ModelTurn, ToolCall  # noqa: E402


@pytest.fixture(autouse=True)
def restore_environ():
    """app.load_settings() calls load_dotenv, which writes to os.environ."""
    import os

    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "orders.csv").write_text(
        "order_id,region,amount,placed_on\n"
        "1,north,10.5,2024-01-05\n2,south,20.0,2024-01-20\n"
        "3,north,7.5,2024-02-03\n4,east,30.0,2024-03-11\n",
        encoding="utf-8",
    )
    (d / "people.csv").write_text("person_id,nickname\n1,ann\n2,bo\n", encoding="utf-8")
    return d


@pytest.fixture
def catalog(data_dir):
    with DataCatalog(data_dir) as cat:
        yield cat


class FakeUpload:
    def __init__(self, name: str, data: bytes = b"a,b\n1,2\n") -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


# ----------------------------------------------------------------- settings


def test_load_settings_reads_env_file(tmp_path, monkeypatch):
    for var in ("LLM_PROVIDER", "OLLAMA_MODEL", "OLLAMA_HOST", "T2SQL_DATA_PATH"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=ollama\nOLLAMA_MODEL=m:1b\nOLLAMA_HOST=http://localhost:1234\n")
    settings = app.load_settings(env)
    assert settings == {
        "configured_provider": "ollama", "invalid_provider": "", "default_provider": "ollama",
        "groq_key_present": False, "groq_model": "llama-3.3-70b-versatile",
        "model": "m:1b", "host": "http://localhost:1234", "data_path": "",
    }


def test_default_data_path(tmp_path):
    assert app.default_data_path({"data_path": ""}) == app.SAMPLE_DATA_PATH
    assert app.default_data_path({"data_path": str(tmp_path)}) == tmp_path
    assert app.default_data_path({"data_path": "data/x"}) == app.ROOT / "data" / "x"


def test_safe_display_host_strips_credentials_and_paths():
    assert app.safe_display_host("http://user:secret@example.com:8080/x?token=1") == "http://example.com:8080"
    assert app.safe_display_host("http://localhost:11434") == "http://localhost:11434"
    assert app.safe_display_host("localhost:11434") == "http://localhost:11434"
    assert "secret" not in app.scrub("failed for http://u:secret@h:1", "http://u:secret@h:1")


# ------------------------------------------------------------------ uploads


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("sales.csv", "sales.csv"),
        ("../../etc/evil.csv", "evil.csv"),
        ("C:\\Users\\x\\My Data (1).PARQUET", "my_data_1.parquet"),
        ("/abs/path/db.sqlite", "db.sqlite"),
        ("2024 report.json", "t_2024_report.json"),
        ("payload.exe", None),
        ("noext", None),
        ("", None),
        (None, None),
    ],
)
def test_safe_upload_name(original, expected):
    assert app.safe_upload_name(original, set()) == expected


def test_safe_upload_name_deduplicates():
    used: set[str] = set()
    assert app.safe_upload_name("a.csv", used) == "a.csv"
    assert app.safe_upload_name("dir/A.csv", used) == "a_2.csv"
    assert app.safe_upload_name("a.CSV", used) == "a_3.csv"


def test_save_uploads_writes_only_inside_destination(tmp_path):
    dest = tmp_path / "uploads"
    dest.mkdir()
    files = [FakeUpload("../../escape.csv"), FakeUpload("ok.json", b"[]"), FakeUpload("bad.py")]
    saved, skipped = app.save_uploads(files, dest)
    assert [p.name for p in saved] == ["escape.csv", "ok.json"]
    assert all(p.parent == dest.resolve() for p in saved)
    assert not (tmp_path / "escape.csv").exists()
    assert skipped == ["bad.py (unsupported type)"]


def test_uploads_signature_changes_with_content():
    a = app.uploads_signature([FakeUpload("x.csv", b"1")])
    assert a == app.uploads_signature([FakeUpload("x.csv", b"1")])
    assert a != app.uploads_signature([FakeUpload("x.csv", b"2")])


# ------------------------------------------------------------------ catalog


@pytest.mark.parametrize(
    ("duck_type", "kind"),
    [
        ("INTEGER", "numeric"),
        ("BIGINT", "numeric"),
        ("DECIMAL(10,2)", "numeric"),
        ("DOUBLE", "numeric"),
        ("DATE", "temporal"),
        ("TIMESTAMP", "temporal"),
        ("TIMESTAMP WITH TIME ZONE", "temporal"),
        ("VARCHAR", "text"),
        ("BOOLEAN", "boolean"),
        ("INTEGER[]", "other"),
        ("STRUCT(a INTEGER)", "other"),
        ("BLOB", "other"),
        ("", "other"),
    ],
)
def test_duckdb_type_kind(duck_type, kind):
    assert app.duckdb_type_kind(duck_type) == kind


def test_dataset_totals_and_schema_summary(catalog):
    overview = catalog.list_tables()
    assert app.dataset_totals(overview) == (2, 6)
    summary = app.schema_summary(catalog.get_table_schema("orders"))
    assert summary.startswith("4 columns")
    assert "temporal" in summary


def test_recording_catalog_delegates_and_records(catalog):
    rec = app.RecordingCatalog(catalog)
    assert rec.table_names() == catalog.table_names()
    result = rec.execute_query("SELECT 1 AS one")
    assert rec.result_for("SELECT 1 AS one") is result
    assert rec.result_for("SELECT 2") is None
    rec.clear()
    assert rec.result_for("SELECT 1 AS one") is None


def test_fetch_preview_is_bounded(catalog):
    preview = app.fetch_preview(catalog, "orders", limit=2)
    assert len(preview) == 2
    assert list(preview.columns) == ["order_id", "region", "amount", "placed_on"]


def test_fetch_preview_unknown_table_is_empty(catalog):
    assert app.fetch_preview(catalog, "nope").empty


# ---------------------------------------------------------- sample prompts


def _identifiers_exist(prompt: str, schemas: list[dict]) -> bool:
    known = {s["table"] for s in schemas} | {c["name"] for s in schemas for c in s["columns"]}
    words = {w.strip("?.,") for w in prompt.split()}
    # Every snake_case-ish token that looks like an identifier must be known.
    candidates = {w for w in words if "_" in w}
    return candidates <= known


def test_sample_prompts_from_metadata(catalog):
    overview = catalog.list_tables()
    schemas = [catalog.get_table_schema(t["table"]) for t in overview]
    prompts = app.generate_sample_prompts(schemas, overview)
    assert prompts == [
        "How does the sum of amount in orders change by month of placed_on?",
        "Which 5 region values in orders have the highest sum of amount?",
        "How many rows are in the orders table?",
    ]
    assert all(_identifiers_exist(p, schemas) for p in prompts)
    assert prompts == app.generate_sample_prompts(schemas, overview)  # deterministic


def test_sample_prompts_fall_back_to_table_names():
    schemas = [
        {"table": "links", "columns": [{"name": "a_id", "type": "INTEGER"}, {"name": "b_id", "type": "INTEGER"}]}
    ]
    overview = [{"table": "links", "row_count": 5}]
    prompts = app.generate_sample_prompts(schemas, overview)
    assert prompts == ["How many rows are in the links table?", "Show 10 sample rows from the links table."]


def test_sample_prompts_text_without_metric():
    schemas = [{"table": "tags", "columns": [{"name": "label", "type": "VARCHAR"}]}]
    prompts = app.generate_sample_prompts(schemas, [{"table": "tags", "row_count": 3}])
    assert prompts[0] == "What are the 5 most common label values in tags?"
    assert len(prompts) == 3


def test_sample_prompts_empty_catalog():
    assert app.generate_sample_prompts([], []) == []


# ---------------------------------------------------------- result helpers


def test_query_result_to_df_makes_display_safe():
    df = app.query_result_to_df(["id", "id", "tags", "mixed"], [[1, 2, [1, 2], 1], [3, 4, {"k": 1}, "x"]])
    assert list(df.columns) == ["id", "id_2", "tags", "mixed"]
    assert df["tags"].tolist() == ["[1, 2]", '{"k": 1}']
    assert df["mixed"].tolist() == ["1", "x"]


def test_chart_eligible():
    assert app.chart_eligible(pd.DataFrame({"k": ["a", "b"], "v": [1, 2]}))
    assert not app.chart_eligible(pd.DataFrame({"v": [1]}))
    assert not app.chart_eligible(pd.DataFrame({"k": ["a", "b"]}))
    assert not app.chart_eligible(pd.DataFrame())
    assert not app.chart_eligible(None)


def test_result_identifier_is_stable_and_distinct():
    a = app.result_identifier(1, "q", "SELECT 1", ["x"])
    assert a == app.result_identifier(1, "q", "SELECT 1", ["x"])
    assert len(a) == 12
    assert a != app.result_identifier(2, "q", "SELECT 1", ["x"])
    assert a != app.result_identifier(1, "q", "SELECT 2", ["x"])


def test_format_latency():
    assert app.format_latency(None) == "—"
    assert app.format_latency(850) == "850 ms"
    assert app.format_latency(12_345) == "12.3 s"


def test_append_history_keeps_most_recent():
    history: list[dict] = []
    for i in range(25):
        app.append_history(history, {"query_index": i}, limit=20)
    assert len(history) == 20
    assert history[0]["query_index"] == 5
    assert history[-1]["query_index"] == 24


def _attempt(n, *, allowed=True, success=True, gtype="passed", error=None, error_type=None):
    return SqlAttempt(
        attempt=n,
        generated_sql=f"select {n}",
        allowed=allowed,
        guardrail_type=gtype,
        reason="ok" if allowed else "rejected",
        normalized_sql=f"SELECT {n} LIMIT 50" if allowed else None,
        executed=allowed,
        success=success,
        error=error,
        error_type=error_type,
        execution_ms=1.5 if success else None,
    )


def _result(attempts, status="success", retries=0, error=None):
    return AgentResult(
        session_id="s", question="q?", question_number=1, status=status, answer="answer",
        sql_attempts=attempts, retries=retries, latency_ms=1234.0, error=error,
    )


def test_history_item_success_is_read_only_verified():
    df = pd.DataFrame({"a": [1, 2]})
    item = app.build_history_item(
        _result([_attempt(1, success=False, error="Binder Error", error_type="duckdb"), _attempt(2)], retries=1),
        query_index=3, provider_label="Ollama", model="m", df=df,
    )
    assert item["sql"] == "SELECT 2 LIMIT 50"
    assert item["read_only_verified"] is True
    assert item["retries"] == 1 and item["sql_attempts"] == 2
    assert item["db_ms"] == 1.5 and item["latency_ms"] == 1234.0
    assert item["chart"] == {"enabled": False, "type": "Auto", "x": None, "y": None}
    assert item["id"] == app.result_identifier(3, "q?", "SELECT 2 LIMIT 50", ["a"])


def test_history_item_guardrail_rejection_is_not_verified():
    blocked = _attempt(1, allowed=False, success=False, gtype="forbidden_operation",
                       error="DROP is not allowed", error_type="guardrail")
    item = app.build_history_item(
        _result([blocked], status="blocked"), query_index=1, provider_label="Ollama", model="m", df=None
    )
    assert item["read_only_verified"] is False
    assert item["sql"] == "select 1"  # the rejected SQL is shown as generated
    assert item["guardrail_type"] == "forbidden_operation"
    assert item["df"] is None


def test_history_item_duckdb_failure_passed_validation():
    failed = _attempt(1, success=False, error="Catalog Error: no column", error_type="duckdb")
    item = app.build_history_item(
        _result([failed], status="failed"), query_index=1, provider_label="Ollama", model="m", df=None
    )
    assert item["read_only_verified"] is True  # it passed the guardrails...
    assert item["execution_error"] == "Catalog Error: no column"  # ...but DuckDB rejected it


def test_history_item_scrubs_secrets():
    res = _result([], status="error", error="api_key=sk-ant-abcdefghijklmnop failed")
    item = app.build_history_item(res, query_index=1, provider_label="Ollama", model="m", df=None)
    assert "sk-ant-abcdefghijklmnop" not in item["error"]


def test_error_item_shape():
    item = app.build_error_item(
        query_index=1, question="q", provider_label="Ollama", model="m",
        status="provider_unavailable", message="Cannot reach",
    )
    assert item["read_only_verified"] is False and item["sql"] is None and item["df"] is None


# ------------------------------------------------------- headless app runs


class ScriptedOllama:
    """Stand-in for OllamaProvider: discovers tables, then runs scripted SQL."""

    name = "ollama"
    sql_template = "SELECT region, sum(amount) AS total FROM {table} GROUP BY region"
    ready_problem: str | None = None
    answer_without_sql = False

    def __init__(self, model=None, host=None, **_kw):
        self.model = model or "fake-model"
        self.host = host or "http://localhost:11434"
        self.step = 0

    def check_ready(self):
        return self.ready_problem

    def user_message(self, text):
        return {"role": "user", "content": text}

    def tool_result_messages(self, results):
        return [{"role": "tool", "tool_name": c.name, "content": payload} for c, payload, _ in results]

    def create(self, messages, system, tools):
        self.step += 1
        if self.step % 3 == 1:
            return self._turn(calls=[ToolCall(id=f"c{self.step}", name="list_tables", input={})])
        if self.step % 3 == 2 and self.answer_without_sql:
            self.step += 1  # skip run_sql entirely and answer from "memory"
            return self._turn(text="The north region leads with 42.")
        if self.step % 3 == 2:
            tables = [t["table"] for t in json.loads(messages[-1]["content"])["tables"]]
            table = "orders" if "orders" in tables else tables[0]
            sql = self.sql_template.format(table=table)
            return self._turn(calls=[ToolCall(id=f"c{self.step}", name="run_sql", input={"sql": sql})])
        return self._turn(text="Here is the breakdown.")

    def _turn(self, text="", calls=None):
        return ModelTurn(
            stop_reason="tool_use" if calls else "end_turn",
            text=text,
            tool_calls=calls or [],
            assistant_message={"role": "assistant", "content": text},
            model=self.model,
        )


FAKE_GROQ_KEY = "gsk_FAKEappTESTkey0123456789abcdef"  # not a real key


class ScriptedGroq(ScriptedOllama):
    """Stand-in for GroqProvider (same script, OpenAI-style tool messages)."""

    name = "groq"
    rate_limited = False
    created_with_secrets: list = []

    def __init__(self, model=None, secrets=None, **_kw):
        super().__init__(model=model or "llama-3.3-70b-versatile")
        ScriptedGroq.created_with_secrets.append(secrets)

    def tool_result_messages(self, results):
        return [{"role": "tool", "tool_call_id": c.id, "content": payload} for c, payload, _ in results]

    def create(self, messages, system, tools):
        if self.rate_limited:
            raise providers.ProviderError(
                "Groq rate limit reached (HTTP 429). Wait a moment and try again, or check your "
                "plan's quota in the Groq console.", kind="rate_limit",
            )
        return super().create(messages, system, tools)


@pytest.fixture
def headless(monkeypatch, tmp_path, data_dir):
    """AppTest factory: fake provider, synthetic data, logs in tmp."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(providers, "OllamaProvider", ScriptedOllama)
    monkeypatch.setattr(providers, "GroqProvider", ScriptedGroq)
    monkeypatch.setattr(agent_mod, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("T2SQL_DATA_PATH", str(data_dir))
    monkeypatch.setenv("OLLAMA_MODEL", "fake-model")
    return lambda: AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def test_app_starts_and_shows_kpis_and_explorer(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    at = headless().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Active Provider"] == "Ollama"
    assert metrics["Last Query Latency"] == "—"
    assert metrics["Total Mounted Tables"].isdigit()
    assert len(at.tabs) == int(metrics["Total Mounted Tables"])
    assert [b.key for b in at.button if (b.key or "").startswith("sample_")] == ["sample_0", "sample_1", "sample_2"]


def test_app_reports_missing_ollama_gracefully(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", "Cannot reach the Ollama server at http://x.")
    at = headless().run()
    assert not at.exception
    assert any("Cannot reach the Ollama server" in e.value for e in at.sidebar.error)
    at.button(key="sample_0").click().run()
    assert not at.exception
    assert any("Cannot reach the Ollama server" in e.value for e in at.error)
    assert not any("Read-Only Verified" in s.value for s in at.success)


def test_app_query_flow_with_chart(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    at = headless().run()
    at.text_input(key="question_input").input("Totals by region?")
    at.button[0].click().run()  # the form's Ask button
    assert not at.exception
    assert any("FROM orders" in c.value for c in at.code)
    assert any("Read-Only Verified" in s.value for s in at.success)
    assert any(m.label == "SQL attempts" and m.value == "1 / 3" for m in at.metric)
    assert at.get("download_button")
    toggle = at.toggle[0]
    assert toggle.label == "Generate Chart" and toggle.value is False
    toggle.set_value(True).run()
    assert len(at.get("plotly_chart")) == 1
    at.selectbox(key=at.selectbox[0].key).set_value("Pie").run()
    assert len(at.get("plotly_chart")) == 1
    at.selectbox(key=at.selectbox[0].key).set_value("Line").run()
    assert not at.get("plotly_chart")
    assert any("No compatible chart" in i.value for i in at.info)
    history = at.session_state["history"]
    assert history[-1]["chart"] == {"enabled": True, "type": "Line", "x": None, "y": None}


def test_app_shows_guardrail_rejection(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    monkeypatch.setattr(ScriptedOllama, "sql_template", "DROP TABLE {table}")
    at = headless().run()
    at.button(key="sample_2").click().run()
    assert not at.exception
    assert not any("Read-Only Verified" in s.value for s in at.success)
    assert any("Not verified" in e.value for e in at.error)
    assert any("DROP TABLE" in c.value for c in at.code)


# ------------------------------------------- regression: no "Success" without SQL


def test_effective_status_requires_executed_sql():
    assert app.effective_status("success", [_attempt(1)]) == "success"
    assert app.effective_status("success", []) == "no_sql"
    failed = _attempt(1, success=False, error="x", error_type="duckdb")
    assert app.effective_status("success", [failed]) == "no_sql"
    assert app.effective_status("blocked", []) == "blocked"


def test_history_item_without_sql_is_not_success():
    for status in ("no_sql", "success"):  # "success" covers an agent without the fix
        item = app.build_history_item(
            _result([], status=status), query_index=1, provider_label="Ollama", model="m", df=None
        )
        assert item["status"] == "no_sql"
        assert item["read_only_verified"] is False and item["sql"] is None


def _status_markdown(at) -> list[str]:
    return [m.value for m in at.markdown if "**" in m.value and ":material/" in m.value]


def test_app_success_sql_shows_success(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    at = headless().run()
    at.button(key="sample_0").click().run()
    assert not at.exception
    assert any("**Success**" in m for m in _status_markdown(at))
    assert any("Read-Only Verified" in s.value for s in at.success)


def test_app_answer_without_sql_never_shows_success(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    monkeypatch.setattr(ScriptedOllama, "answer_without_sql", True)
    at = headless().run()
    at.button(key="sample_0").click().run()
    assert not at.exception
    assert at.session_state["history"][-1]["status"] == "no_sql"
    statuses = _status_markdown(at)
    assert statuses and not any("Success" in m for m in statuses)
    assert any("No SQL ran" in m for m in statuses)
    assert any("without running any SQL" in w.value for w in at.warning)
    assert not any("Read-Only Verified" in s.value for s in at.success)
    assert any("No SQL was generated" in i.value for i in at.info)


def test_app_guardrail_rejection_never_shows_success(headless, monkeypatch):
    monkeypatch.setattr(ScriptedOllama, "ready_problem", None)
    monkeypatch.setattr(ScriptedOllama, "sql_template", "DELETE FROM {table}")
    at = headless().run()
    at.button(key="sample_0").click().run()
    assert not at.exception
    statuses = _status_markdown(at)
    assert any("Blocked by guardrails" in m for m in statuses)
    assert not any("Success" in m for m in statuses)
    assert not any("Read-Only Verified" in s.value for s in at.success)


# ------------------------------------------------- Groq Cloud and provider routing


def test_safe_secrets_never_raises_and_hides_values():
    class Broken:
        def __getitem__(self, key):
            raise FileNotFoundError("No secrets found at /private/path/secrets.toml")

    assert app.SafeSecrets(Broken()).get("GROQ_API_KEY") is None
    good = app.SafeSecrets({"GROQ_API_KEY": FAKE_GROQ_KEY, "nested": {"a": 1}})
    assert good.get("GROQ_API_KEY") == FAKE_GROQ_KEY
    assert good.get("nested") is None and good.get("missing", "d") == "d"
    assert FAKE_GROQ_KEY not in repr(good)
    assert app.SafeSecrets().get("GROQ_API_KEY") is None  # real st.secrets, no secrets.toml


def test_load_settings_detects_key_from_secrets_without_exposing_it(tmp_path):
    settings = app.load_settings(tmp_path / "none.env", secrets=app.SafeSecrets({"GROQ_API_KEY": FAKE_GROQ_KEY}))
    assert settings["default_provider"] == "groq" and settings["groq_key_present"] is True
    assert FAKE_GROQ_KEY not in json.dumps(settings)


def test_load_settings_flags_unknown_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    settings = app.load_settings(tmp_path / "none.env")
    assert settings["default_provider"] == "ollama" and settings["invalid_provider"] == "openai"


def test_provider_state():
    assert app.provider_state("groq", None) == "groq_ready"
    assert app.provider_state("groq", app.GROQ_KEY_MISSING_MESSAGE) == "groq_key_missing"
    assert app.provider_state("groq", "Groq rejected the API key") == "groq_error"
    assert app.provider_state("ollama", None) == "local_ready"
    assert app.provider_state("ollama", "Cannot reach") == "local_unavailable"


def test_rate_limited_result_gets_its_own_status():
    res = _result([], status="error")
    res.error, res.error_kind = "Groq rate limit reached (HTTP 429).", "rate_limit"
    item = app.build_history_item(res, query_index=1, provider_label="Groq", model="m", df=None)
    assert item["status"] == "rate_limited" and item["read_only_verified"] is False


def _session_text(at) -> str:
    text = repr(at.session_state)
    assert "history" in text  # the repr really lists the stored values
    return text + repr(at.session_state["history"])


def test_app_starts_without_secrets_in_local_mode(headless):
    at = headless().run()
    assert not at.exception
    assert at.radio(key="provider_choice").value == "ollama"
    assert any("Local mode · Ready" in s.value for s in at.sidebar.success)
    assert {m.label: m.value for m in at.metric}["Active Provider"] == "Ollama"
    assert "Text-to-SQL Analytics Agent" in [t.value for t in at.title]


def test_app_groq_selected_without_key_shows_setup_message(headless):
    at = headless().run()
    at.radio(key="provider_choice").set_value("groq").run()
    assert not at.exception
    assert any("Groq key missing" in w.value for w in at.sidebar.warning)
    at.button(key="sample_0").click().run()
    assert not at.exception
    item = at.session_state["history"][-1]
    assert item["status"] == "missing_key" and item["sql"] is None
    assert not any("Success" in m for m in _status_markdown(at))
    at.radio(key="provider_choice").set_value("ollama").run()  # local mode still works
    at.button(key="sample_0").click().run()
    assert at.session_state["history"][-1]["status"] == "success"


def test_app_defaults_to_groq_when_key_in_environment(headless, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ_KEY)
    at = headless().run()
    assert not at.exception
    assert at.radio(key="provider_choice").value == "groq"
    assert any("Cloud / Groq mode · Ready" in s.value for s in at.sidebar.success)
    assert {m.label: m.value for m in at.metric}["Active Provider"] == "Groq"
    at.button(key="sample_0").click().run()
    assert not at.exception
    item = at.session_state["history"][-1]
    assert item["status"] == "success" and item["provider"] == "Groq"
    assert item["model"] == "llama-3.3-70b-versatile" and item["read_only_verified"]
    assert any("Read-Only Verified" in s.value for s in at.success)
    page = " ".join(e.value for e in [*at.markdown, *at.caption, *at.success, *at.code] if isinstance(e.value, str))
    assert FAKE_GROQ_KEY not in page and FAKE_GROQ_KEY not in _session_text(at)


def test_app_reads_key_from_streamlit_secrets(headless):
    ScriptedGroq.created_with_secrets.clear()
    at = headless()
    at.secrets["GROQ_API_KEY"] = FAKE_GROQ_KEY
    at.run()
    assert not at.exception
    assert at.radio(key="provider_choice").value == "groq"
    assert any("Cloud / Groq mode · Ready" in s.value for s in at.sidebar.success)
    assert type(ScriptedGroq.created_with_secrets[-1]).__name__ == "SafeSecrets"
    assert FAKE_GROQ_KEY not in _session_text(at)


def test_app_explicit_local_choice_overrides_key(headless, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ_KEY)
    at = headless().run()
    at.radio(key="provider_choice").set_value("ollama").run()
    at.button(key="sample_0").click().run()
    assert not at.exception
    assert at.session_state["history"][-1]["provider"] == "Ollama"


def test_app_rate_limit_is_friendly(headless, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ_KEY)
    monkeypatch.setattr(ScriptedGroq, "rate_limited", True)
    at = headless().run()
    at.button(key="sample_0").click().run()
    assert not at.exception
    assert at.session_state["history"][-1]["status"] == "rate_limited"
    assert any("Rate limited" in m for m in _status_markdown(at))
    assert any("Wait a minute" in w.value for w in at.warning)
    assert not any("Success" in m for m in _status_markdown(at))
