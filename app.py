"""Text-to-SQL Analytics Dashboard - local Streamlit UI over Ollama + DuckDB.

Run locally:
    streamlit run app.py

This module is UI only. Everything that matters for safety stays where it was:

* ``src.db.DataCatalog`` mounts files as sandboxed, read-only DuckDB views;
* ``src.agent.SQLAgent`` runs the tool loop (3 SQL attempts, exact error
  feedback, JSONL logging) and validates every query with
  ``src.guardrails.validate_sql`` before DuckDB sees it;
* ``src.providers.OllamaProvider`` talks to the local Ollama server;
* ``src.charts.auto_build_chart`` builds charts deterministically from the
  result's dtypes. No model-written Python or plotting code is ever run.

The dashboard always uses Ollama. ``OLLAMA_MODEL`` and ``OLLAMA_HOST`` are read
from the project's ``.env``. Streamlit Community Cloud cannot reach a local
Ollama server, so this app is meant to run on your own machine.

The helper functions above ``main()`` are pure and unit-tested without a
browser or a live model (``tests/test_app.py``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src import guardrails
from src.agent import MAX_SQL_ATTEMPTS, AgentResult, SqlAttempt, SQLAgent, redact
from src.charts import CHART_TYPES, NUMERIC, auto_build_chart, classify_columns
from src.db import (
    DEFAULT_MAX_FETCH_ROWS,
    SUPPORTED_EXTENSIONS,
    DataCatalog,
    quote_identifier,
    sanitize_identifier,
)
from src.providers import OLLAMA_DEFAULT_HOST, OLLAMA_DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"
SAMPLE_DATA_PATH = ROOT / "data" / "sample"

PAGE_TITLE = "Text-to-SQL Analytics Dashboard"
MAX_HISTORY = 20
PREVIEW_ROWS = 100
MAX_UPLOAD_FILES = 20
UPLOAD_TYPES = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]
EMPTY = "—"

STATUS_LABELS = {
    "success": ("Success", "green", ":material/check_circle:"),
    "partial": ("Partial: last query failed", "orange", ":material/warning:"),
    "failed": ("Failed", "red", ":material/error:"),
    "blocked": ("Blocked by guardrails", "red", ":material/block:"),
    "no_sql": ("No SQL ran: answer not verified", "orange", ":material/report:"),
    "refused": ("Refused", "orange", ":material/do_not_disturb_on:"),
    "error": ("Error", "red", ":material/error:"),
    "provider_unavailable": ("Ollama unavailable", "red", ":material/cloud_off:"),
}

_ID_LIKE_RE = re.compile(r"(^id$|_id$|[a-z]Id$|^ID$)")

# --------------------------------------------------------------------------- #
# Settings and secrets hygiene
# --------------------------------------------------------------------------- #


def load_settings(env_path: Path = ENV_PATH) -> dict[str, str]:
    """Read Ollama settings from the root .env (real env vars take precedence)."""
    load_dotenv(env_path, override=False)
    return {
        "configured_provider": (os.environ.get("LLM_PROVIDER") or "ollama").strip().lower(),
        "model": (os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL).strip(),
        "host": (os.environ.get("OLLAMA_HOST") or OLLAMA_DEFAULT_HOST).strip(),
        "data_path": (os.environ.get("T2SQL_DATA_PATH") or "").strip(),
    }


def default_data_path(settings: dict[str, str]) -> Path:
    """Data used when nothing is uploaded: $T2SQL_DATA_PATH, else data/sample."""
    raw = settings.get("data_path") or ""
    if not raw:
        return SAMPLE_DATA_PATH
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def safe_display_host(host: str) -> str:
    """Show scheme://host:port only: drop credentials, paths and query strings."""
    try:
        parts = urlsplit(host if "://" in host else f"http://{host}")
        if not parts.hostname:
            return "(custom host)"
        netloc = parts.hostname + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return "(custom host)"
    return urlunsplit((parts.scheme, netloc, "", "", ""))


def scrub(text: Any, host: str | None = None) -> str:
    """Redact credential-like strings and the raw host URL from a message."""
    out = redact(str(text))
    if host and host != safe_display_host(host):
        out = out.replace(host, safe_display_host(host))
    return out


# --------------------------------------------------------------------------- #
# Uploads (application-controlled paths only)
# --------------------------------------------------------------------------- #


def safe_upload_name(original: str | None, used: set[str]) -> str | None:
    """Return a generated, sanitized file name for an upload, or None if unsupported.

    Only the extension (checked against an allowlist) and a sanitized stem
    survive; directory parts, drive letters and odd characters are discarded,
    so the uploaded name can never choose where the file is written.
    """
    if not original:
        return None
    base = PurePosixPath(str(original).replace("\\", "/")).name
    suffix = PurePosixPath(base).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return None
    stem = sanitize_identifier(PurePosixPath(base).stem)
    name, n = f"{stem}{suffix}", 2
    while name in used:
        name, n = f"{stem}_{n}{suffix}", n + 1
    used.add(name)
    return name


def uploads_signature(files: Iterable[Any]) -> str:
    """Stable fingerprint of a set of uploads (names + content hashes)."""
    digest = hashlib.sha256()
    for f in files:
        digest.update(str(getattr(f, "name", "")).encode("utf-8", "replace"))
        digest.update(hashlib.sha256(f.getvalue()).digest())
    return digest.hexdigest()[:16]


def save_uploads(files: Iterable[Any], dest: Path) -> tuple[list[Path], list[str]]:
    """Write uploads into ``dest`` under generated names. Returns (saved, skipped)."""
    dest = Path(dest).resolve()
    saved: list[Path] = []
    skipped: list[str] = []
    used: set[str] = set()
    for i, f in enumerate(files):
        original = str(getattr(f, "name", "") or "")
        if i >= MAX_UPLOAD_FILES:
            skipped.append(f"{original} (more than {MAX_UPLOAD_FILES} files)")
            continue
        name = safe_upload_name(original, used)
        if name is None:
            skipped.append(f"{original} (unsupported type)")
            continue
        target = (dest / name).resolve()
        if target.parent != dest:  # defense in depth; cannot happen with sanitized names
            skipped.append(f"{original} (invalid name)")
            continue
        target.write_bytes(f.getvalue())
        saved.append(target)
    return saved, skipped


# --------------------------------------------------------------------------- #
# Catalog helpers
# --------------------------------------------------------------------------- #


class RecordingCatalog:
    """Read-through proxy over ``DataCatalog`` that remembers executed results.

    The agent validates SQL with the guardrails *before* it calls
    ``execute_query``; this proxy only keeps a copy of what came back, so the
    UI can show the exact result rows without running the SQL a second time.
    """

    def __init__(self, catalog: DataCatalog) -> None:
        self._catalog = catalog
        self.executed: list[tuple[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._catalog, name)

    def execute_query(self, sql: str, max_rows: int = DEFAULT_MAX_FETCH_ROWS):
        result = self._catalog.execute_query(sql, max_rows=max_rows)
        self.executed.append((sql, result))
        return result

    def clear(self) -> None:
        self.executed.clear()

    def result_for(self, sql: str | None):
        if sql is None:
            return None
        for ran, result in reversed(self.executed):
            if ran == sql:
                return result
        return None


def duckdb_type_kind(type_name: str) -> str:
    """Classify a DuckDB type string as numeric/temporal/text/boolean/other."""
    t = (type_name or "").strip().upper()
    if not t or "[" in t or t.startswith(("STRUCT", "MAP", "LIST", "UNION", "ARRAY")):
        return "other"
    base = re.split(r"[\s(]", t, maxsplit=1)[0]
    if base in {
        "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT", "UTINYINT",
        "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "FLOAT", "DOUBLE", "REAL",
        "DECIMAL", "NUMERIC",
    }:
        return "numeric"
    if base in {"DATE", "TIMESTAMP", "TIMESTAMPTZ", "DATETIME"} or base.startswith("TIMESTAMP_"):
        return "temporal"
    if base in {"BOOLEAN", "BOOL"}:
        return "boolean"
    if base in {"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "ENUM"}:
        return "text"
    return "other"


def is_id_like(column: str) -> bool:
    return bool(_ID_LIKE_RE.search(column))


def dataset_totals(overview: list[dict[str, Any]]) -> tuple[int, int]:
    return len(overview), sum(int(t.get("row_count") or 0) for t in overview)


def schema_summary(schema: dict[str, Any]) -> str:
    """One-line summary such as '9 columns: 4 numeric, 4 text, 1 temporal'."""
    kinds: dict[str, int] = {}
    for col in schema.get("columns", []):
        kind = duckdb_type_kind(col["type"])
        kinds[kind] = kinds.get(kind, 0) + 1
    order = ["numeric", "text", "temporal", "boolean", "other"]
    parts = [f"{kinds[k]} {k}" for k in order if kinds.get(k)]
    n = len(schema.get("columns", []))
    return f"{n} column{'s' if n != 1 else ''}" + (f": {', '.join(parts)}" if parts else "")


def generate_sample_prompts(
    schemas: list[dict[str, Any]], overview: list[dict[str, Any]], n: int = 3
) -> list[str]:
    """Build ``n`` deterministic example questions from discovered metadata only.

    Every identifier in a prompt is a table or column name that exists in
    ``schemas``. Preference order: a date trend, a top-N by a metric, a row
    count; then generic prompts based on table names.
    """
    rows = {t["table"]: int(t.get("row_count") or 0) for t in overview}
    ordered = sorted(schemas, key=lambda s: (-rows.get(s["table"], 0), s["table"]))
    prompts: list[str] = []

    def add(prompt: str) -> None:
        if prompt not in prompts and len(prompts) < n:
            prompts.append(prompt)

    def cols(schema: dict[str, Any], kind: str) -> list[str]:
        return [c["name"] for c in schema["columns"] if duckdb_type_kind(c["type"]) == kind]

    def metrics(schema: dict[str, Any]) -> list[str]:
        return [c for c in cols(schema, "numeric") if not is_id_like(c)]

    for s in ordered:
        dates, nums = cols(s, "temporal"), metrics(s)
        if dates and nums:
            add(f"How does the sum of {nums[0]} in {s['table']} change by month of {dates[0]}?")
            break

    found_top = False
    for s in ordered:
        texts, nums = cols(s, "text"), metrics(s)
        if texts and nums:
            add(f"Which 5 {texts[0]} values in {s['table']} have the highest sum of {nums[0]}?")
            found_top = True
            break
    if not found_top:
        for s in ordered:
            texts = cols(s, "text")
            if texts:
                add(f"What are the 5 most common {texts[0]} values in {s['table']}?")
                break

    for s in ordered:
        add(f"How many rows are in the {s['table']} table?")
    for s in ordered:
        add(f"Show 10 sample rows from the {s['table']} table.")
    return prompts


def fetch_preview(catalog: DataCatalog, table: str, limit: int = PREVIEW_ROWS) -> pd.DataFrame:
    """Bounded preview of a mounted table, routed through the same guardrails."""
    verdict = guardrails.validate_sql(
        f"SELECT * FROM {quote_identifier(table)}", catalog.table_names(), max_rows=limit
    )
    if not verdict.allowed:
        return pd.DataFrame()
    result = catalog.execute_query(verdict.normalized_sql, max_rows=limit)
    return query_result_to_df(result.columns, result.rows)


# --------------------------------------------------------------------------- #
# Result helpers
# --------------------------------------------------------------------------- #


def unique_column_names(columns: Iterable[Any]) -> list[str]:
    """Make result column names unique (``id``, ``id_2``, ...) for display."""
    seen: set[str] = set()
    out: list[str] = []
    for col in columns:
        base = str(col) if str(col) else "column"
        name, n = base, 2
        while name in seen:
            name, n = f"{base}_{n}", n + 1
        seen.add(name)
        out.append(name)
    return out


def query_result_to_df(columns: Iterable[Any], rows: Iterable[Iterable[Any]]) -> pd.DataFrame:
    """Turn JSON-safe result rows into a DataFrame that Streamlit can render.

    Nested values (lists/dicts) become JSON text, and object columns with mixed
    Python types become text, so Arrow serialization never fails.
    """
    names = unique_column_names(columns)
    df = pd.DataFrame([list(r) for r in rows], columns=names)
    for col in df.columns:
        if not pd.api.types.is_object_dtype(df[col].dtype):
            continue
        values = df[col].dropna()
        if values.map(lambda v: isinstance(v, (list, dict, tuple))).any():
            df[col] = df[col].map(
                lambda v: v if v is None else json.dumps(v, default=str, ensure_ascii=False)
                if isinstance(v, (list, dict, tuple)) else str(v)
            )
        elif len({type(v) for v in values}) > 1:
            df[col] = df[col].map(lambda v: v if v is None else str(v))
    return df


def chart_eligible(df: pd.DataFrame | None) -> bool:
    """A chart control is offered for >1 row with at least one numeric column."""
    if df is None or len(df) <= 1:
        return False
    return any(kind == NUMERIC for kind in classify_columns(df).values())


def result_identifier(query_index: int, question: str, sql: str | None, columns: Iterable[Any]) -> str:
    """Deterministic id for a result, used for widget keys and chart state."""
    payload = json.dumps([int(query_index), question, sql or "", [str(c) for c in columns]])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def displayed_attempt(attempts: list[SqlAttempt]) -> SqlAttempt | None:
    """The attempt whose SQL the UI shows: last success, else the last attempt."""
    ok = [a for a in attempts if a.success]
    if ok:
        return ok[-1]
    return attempts[-1] if attempts else None


def read_only_verified(attempt: SqlAttempt | None) -> bool:
    """True only if this exact SQL passed every sqlglot guardrail."""
    return bool(
        attempt is not None
        and attempt.allowed
        and attempt.guardrail_type == guardrails.PASSED
        and attempt.normalized_sql
    )


def effective_status(status: str, attempts: list[SqlAttempt]) -> str:
    """Never report success unless a SQL query actually executed successfully.

    The agent already returns ``no_sql`` for answers without SQL; this is a
    second check so the dashboard cannot show "Success" for an unbacked answer.
    """
    if status == "success" and not any(a.success and a.executed for a in attempts):
        return "no_sql"
    return status


NO_SQL_MESSAGE = (
    "The model answered without running any SQL, so this answer is not backed by a "
    "query result. Rephrase the question or ask again to get a verified result."
)


def format_latency(ms: float | None) -> str:
    if ms is None:
        return EMPTY
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.1f} s"


def _now() -> str:
    return _dt.datetime.now().strftime("%H:%M:%S")


def build_history_item(
    result: AgentResult,
    *,
    query_index: int,
    provider_label: str,
    model: str,
    df: pd.DataFrame | None,
    truncated: bool = False,
    host: str | None = None,
) -> dict[str, Any]:
    """Snapshot of one answered question, safe to keep in session state."""
    attempt = displayed_attempt(result.sql_attempts)
    sql = None
    if attempt is not None:
        sql = attempt.normalized_sql or attempt.generated_sql
    columns = list(df.columns) if df is not None else []
    executed = [a for a in result.sql_attempts if a.execution_ms is not None]
    return {
        "id": result_identifier(query_index, result.question, sql, columns),
        "query_index": query_index,
        "timestamp": _now(),
        "question": result.question,
        "provider": provider_label,
        "model": model,
        "status": effective_status(result.status, result.sql_attempts),
        "answer": scrub(result.answer, host),
        "error": scrub(result.error, host) if result.error else None,
        "sql": sql,
        "read_only_verified": read_only_verified(attempt),
        "guardrail_type": attempt.guardrail_type if attempt else None,
        "guardrail_reason": attempt.reason if attempt else None,
        "execution_error": attempt.error if attempt and not attempt.success else None,
        "limit_injected": bool(attempt and attempt.limit_injected),
        "retries": result.retries,
        "sql_attempts": len(result.sql_attempts),
        "attempts": [
            {
                "attempt": a.attempt,
                "guardrail_type": a.guardrail_type,
                "success": a.success,
                "error": a.error,
                "sql": a.normalized_sql or a.generated_sql,
            }
            for a in result.sql_attempts
        ],
        "latency_ms": result.latency_ms,
        "db_ms": executed[-1].execution_ms if executed else None,
        "df": df,
        "truncated": truncated,
        "chart": {"enabled": False, "type": "Auto", "x": None, "y": None},
    }


def build_error_item(
    *, query_index: int, question: str, provider_label: str, model: str, status: str, message: str
) -> dict[str, Any]:
    """History entry for a question that never reached the agent loop."""
    return {
        "id": result_identifier(query_index, question, None, []),
        "query_index": query_index,
        "timestamp": _now(),
        "question": question,
        "provider": provider_label,
        "model": model,
        "status": status,
        "answer": "",
        "error": message,
        "sql": None,
        "read_only_verified": False,
        "guardrail_type": None,
        "guardrail_reason": None,
        "execution_error": None,
        "limit_injected": False,
        "retries": 0,
        "sql_attempts": 0,
        "attempts": [],
        "latency_ms": None,
        "db_ms": None,
        "df": None,
        "truncated": False,
        "chart": {"enabled": False, "type": "Auto", "x": None, "y": None},
    }


def append_history(history: list[dict[str, Any]], item: dict[str, Any], limit: int = MAX_HISTORY) -> None:
    history.append(item)
    del history[:-limit]


# --------------------------------------------------------------------------- #
# Session state: provider, catalog, agent
# --------------------------------------------------------------------------- #

PROVIDER_LABEL = "Ollama"


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("history", [])
    ss.setdefault("query_index", 0)
    ss.setdefault("pending_question", None)
    ss.setdefault("ollama_status", None)


def get_provider(settings: dict[str, str]):
    """One OllamaProvider per session (rebuilt if model/host change)."""
    from src.providers import OllamaProvider  # looked up at call time (tests patch it)

    key = (settings["model"], settings["host"])
    cached = st.session_state.get("provider")
    if cached is not None and cached[0] == key:
        return cached[1]
    provider = OllamaProvider(model=settings["model"], host=settings["host"])
    st.session_state["provider"] = (key, provider)
    st.session_state["ollama_status"] = None
    return provider


def check_ollama(provider, host: str, force: bool = False) -> str | None:
    """Return None when Ollama and the model are ready, else a readable reason."""
    status = st.session_state.get("ollama_status")
    if status is not None and not force:
        return status["problem"]
    try:
        problem = provider.check_ready()
    except Exception as exc:  # never let a readiness probe crash the page
        problem = f"Could not check Ollama: {type(exc).__name__}: {exc}"
    problem = scrub(problem, host) if problem else None
    st.session_state["ollama_status"] = {"problem": problem, "checked": time.time()}
    return problem


def close_bundle(bundle: dict[str, Any] | None) -> None:
    if not bundle:
        return
    catalog = bundle.get("catalog")
    if catalog is not None:
        try:
            catalog.close()
        except Exception:
            pass
    tmpdir = bundle.get("tmpdir")
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)


def build_bundle(uploaded_files: list[Any], default_path: Path = SAMPLE_DATA_PATH) -> dict[str, Any]:
    """Mount uploads (or the bundled sample data) and precompute explorer data."""
    tmpdir: str | None = None
    skipped: list[str] = []
    if uploaded_files:
        tmpdir = tempfile.mkdtemp(prefix="t2sql_uploads_")
        saved, skipped = save_uploads(uploaded_files, Path(tmpdir))
        if not saved:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return {"error": "None of the uploaded files could be used.", "skipped": skipped}
        data_path, label = Path(tmpdir), f"{len(saved)} uploaded file(s)"
    else:
        if not default_path.exists():
            return {
                "error": "No data loaded. The default data folder is missing; "
                "upload a CSV, Parquet, JSON or SQLite file in the sidebar.",
                "skipped": [],
            }
        is_sample = default_path.resolve() == SAMPLE_DATA_PATH.resolve()
        data_path, label = default_path, "bundled sample data" if is_sample else "default data folder"

    try:
        catalog = DataCatalog(data_path)
        overview = catalog.list_tables()
        schemas = {t["table"]: catalog.get_table_schema(t["table"]) for t in overview}
        previews = {t["table"]: fetch_preview(catalog, t["table"]) for t in overview}
    except Exception as exc:  # FileNotFoundError, ValueError, duckdb.Error, ...
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return {"error": f"Could not load the data: {scrub(exc)}", "skipped": skipped}

    return {
        "catalog": catalog,
        "recorder": RecordingCatalog(catalog),
        "agent": None,
        "overview": overview,
        "schemas": schemas,
        "previews": previews,
        "warnings": [scrub(w) for w in catalog.warnings],
        "skipped": skipped,
        "label": label,
        "tmpdir": tmpdir,
    }


def ensure_bundle(uploaded_files: list[Any], default_path: Path = SAMPLE_DATA_PATH) -> dict[str, Any]:
    key = f"uploads:{uploads_signature(uploaded_files)}" if uploaded_files else f"default:{default_path}"
    bundle = st.session_state.get("bundle")
    if bundle is not None and bundle.get("key") == key:
        return bundle
    close_bundle(bundle)
    bundle = build_bundle(uploaded_files, default_path)
    bundle["key"] = key
    st.session_state["bundle"] = bundle
    return bundle


def get_agent(bundle: dict[str, Any], provider) -> SQLAgent:
    if bundle.get("agent") is None or bundle["agent"].provider is not provider:
        bundle["agent"] = SQLAgent(bundle["recorder"], provider=provider)
    return bundle["agent"]


def run_question(question: str, bundle: dict[str, Any], provider, settings: dict[str, str]) -> dict[str, Any]:
    """Send one question through the existing agent loop and snapshot the result."""
    ss = st.session_state
    ss["query_index"] += 1
    qi = ss["query_index"]
    common = {"query_index": qi, "question": question, "provider_label": PROVIDER_LABEL, "model": settings["model"]}

    problem = check_ollama(provider, settings["host"], force=True)
    if problem:
        return build_error_item(status="provider_unavailable", message=problem, **common)

    recorder: RecordingCatalog = bundle["recorder"]
    recorder.clear()
    try:
        result = get_agent(bundle, provider).ask(question)
    except Exception as exc:
        return build_error_item(
            status="error", message=scrub(f"{type(exc).__name__}: {exc}", settings["host"]), **common
        )

    executed = recorder.result_for(result.final_sql)
    df = query_result_to_df(executed.columns, executed.rows) if executed is not None else None
    return build_history_item(
        result,
        query_index=qi,
        provider_label=PROVIDER_LABEL,
        model=settings["model"],
        df=df,
        truncated=bool(executed is not None and executed.truncated),
        host=settings["host"],
    )


def _queue_question(question: str) -> None:
    question = (question or "").strip()
    if question:
        st.session_state["pending_question"] = question
        st.session_state["question_input"] = question


def _submit_from_form() -> None:
    _queue_question(st.session_state.get("question_input", ""))


def _recheck_ollama() -> None:
    st.session_state["ollama_status"] = None


def _clear_history() -> None:
    st.session_state["history"] = []
    bundle = st.session_state.get("bundle")
    if bundle and bundle.get("agent") is not None:
        bundle["agent"].reset()


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_sidebar_provider(settings: dict[str, str], problem: str | None) -> None:
    st.subheader("LLM provider")
    st.markdown("**Ollama** (local only)")
    if settings["configured_provider"] != "ollama":
        st.warning(
            f"LLM_PROVIDER is '{settings['configured_provider'][:40]}' in .env. "
            "This dashboard always uses Ollama; the CLI still honours LLM_PROVIDER."
        )
    if problem:
        st.error(problem, icon=":material/cloud_off:")
    else:
        st.success("Server reachable, model available", icon=":material/check_circle:")
    st.caption(f"Model: `{settings['model']}`  \nHost: `{safe_display_host(settings['host'])}`")
    st.button("Re-check Ollama", on_click=_recheck_ollama, width="stretch")


def render_sidebar_tables(bundle: dict[str, Any]) -> None:
    st.subheader("Mounted tables")
    if bundle.get("error"):
        st.info("No tables mounted.")
        return
    st.caption(f"Source: {bundle['label']}")
    overview = pd.DataFrame(bundle["overview"]).rename(
        columns={"table": "Table", "source_format": "Format", "column_count": "Cols", "row_count": "Rows"}
    )
    st.dataframe(overview, hide_index=True, width="stretch")
    for warning in bundle["warnings"]:
        st.warning(warning)
    for skipped in bundle["skipped"]:
        st.warning(f"Skipped upload: {skipped}")


def render_kpis(bundle: dict[str, Any], settings: dict[str, str], history: list[dict[str, Any]]) -> None:
    n_tables, n_rows = dataset_totals(bundle.get("overview") or [])
    last = history[-1] if history else None
    cols = st.columns(4)
    cols[0].metric("Total Mounted Tables", f"{n_tables:,}" if n_tables else EMPTY, border=True)
    cols[1].metric("Total Rows Across Dataset", f"{n_rows:,}" if n_tables else EMPTY, border=True)
    cols[2].metric("Active Provider", PROVIDER_LABEL, help=f"Model: {settings['model']}", border=True)
    cols[3].metric(
        "Last Query Latency",
        format_latency(last["latency_ms"]) if last else EMPTY,
        help="End-to-end time for the last question (model + DuckDB).",
        border=True,
    )


def render_explorer(bundle: dict[str, Any]) -> None:
    st.subheader("Database Explorer")
    overview = bundle["overview"]
    tabs = st.tabs([t["table"] for t in overview])
    for tab, meta in zip(tabs, overview):
        name = meta["table"]
        schema = bundle["schemas"][name]
        with tab:
            left, right = st.columns([1, 2], gap="medium")
            with left:
                st.markdown(f"**`{name}`** · {meta['source_format']}")
                m1, m2 = st.columns(2)
                m1.metric("Rows", f"{meta['row_count']:,}")
                m2.metric("Columns", f"{meta['column_count']:,}")
                st.caption(schema_summary(schema))
                schema_df = pd.DataFrame(
                    [
                        {"Column": c["name"], "Type": c["type"], "Nullable": c["nullable"]}
                        for c in schema["columns"]
                    ]
                )
                st.dataframe(schema_df, hide_index=True, width="stretch", height=260)
            with right:
                st.markdown("**Sample rows**")
                samples = schema.get("sample_rows") or []
                if samples:
                    st.dataframe(
                        query_result_to_df(samples[0].keys(), [list(r.values()) for r in samples]),
                        hide_index=True,
                        width="stretch",
                    )
                else:
                    st.caption("This table is empty.")
                preview = bundle["previews"][name]
                st.markdown(f"**Preview** · first {min(len(preview), PREVIEW_ROWS)} rows")
                st.dataframe(preview, hide_index=True, width="stretch", height=240)


def render_question_bar(bundle: dict[str, Any]) -> None:
    st.subheader("Ask a question")
    with st.form("question_form", clear_on_submit=False, border=True):
        c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
        c1.text_input(
            "Question",
            key="question_input",
            placeholder="Ask anything about the mounted tables, in plain English",
            label_visibility="collapsed",
        )
        c2.form_submit_button("Ask", type="primary", on_click=_submit_from_form, width="stretch")

    prompts = generate_sample_prompts(list(bundle["schemas"].values()), bundle["overview"])
    if prompts:
        st.caption("Try one of these (generated from the mounted schema):")
        cols = st.columns(len(prompts))
        for i, (col, prompt) in enumerate(zip(cols, prompts)):
            col.button(
                prompt, key=f"sample_{i}", on_click=_queue_question, args=(prompt,), width="stretch"
            )


def _status_line(item: dict[str, Any]) -> str:
    label, color, icon = STATUS_LABELS.get(item["status"], (item["status"], "gray", ":material/info:"))
    return f":{color}[{icon} **{label}**]"


def render_chart_controls(item: dict[str, Any]) -> None:
    df: pd.DataFrame = item["df"]
    rid = item["id"]
    state = item["chart"]
    enabled = st.toggle("Generate Chart", value=state["enabled"], key=f"chart_on_{rid}")
    state["enabled"] = enabled
    if not enabled:
        return
    columns = list(df.columns)
    axis_options: list[str | None] = [None, *columns]

    def axis_label(value: str | None) -> str:
        return "None" if value is None else value

    c1, c2, c3 = st.columns(3)
    chart_type = c1.selectbox(
        "Chart Type",
        CHART_TYPES,
        index=CHART_TYPES.index(state["type"]) if state["type"] in CHART_TYPES else 0,
        key=f"chart_type_{rid}",
    )
    x_col = c2.selectbox(
        "X-Axis",
        axis_options,
        index=axis_options.index(state["x"]) if state["x"] in axis_options else 0,
        format_func=axis_label,
        key=f"chart_x_{rid}",
    )
    y_col = c3.selectbox(
        "Y-Axis",
        axis_options,
        index=axis_options.index(state["y"]) if state["y"] in axis_options else 0,
        format_func=axis_label,
        key=f"chart_y_{rid}",
    )
    state.update(type=chart_type, x=x_col, y=y_col)

    figure = auto_build_chart(df, chart_type=chart_type, x_col=x_col, y_col=y_col)
    if figure is not None:
        st.plotly_chart(figure, width="stretch", key=f"chart_fig_{rid}")
    else:
        st.info("No compatible chart could be created for this result.")


def render_result(item: dict[str, Any], nested: bool = False) -> None:
    rid = item["id"]
    st.markdown(f"{_status_line(item)} &nbsp; {item['question']}")
    if item["status"] == "no_sql":
        st.warning(NO_SQL_MESSAGE, icon=":material/report:")
    if item["error"]:
        if item["status"] in {"success", "partial", "no_sql"}:
            st.warning(item["error"])
        else:
            st.error(item["error"])
    if item["answer"]:
        with st.container(border=True):
            st.markdown(item["answer"].replace("$", "\\$"))

    left_col, right_col = st.columns([1, 1.3], gap="medium")
    with left_col:
        st.markdown("**Generated SQL**")
        if item["sql"]:
            st.code(item["sql"], language="sql")
            if item["read_only_verified"]:
                st.success("Read-Only Verified (passed all sqlglot guardrails)", icon=":material/verified_user:")
            else:
                st.error(
                    f"Not verified: {item['guardrail_type']}. {item['guardrail_reason'] or ''}",
                    icon=":material/gpp_bad:",
                )
            if item["execution_error"] and item["read_only_verified"]:
                st.error(f"Execution error: {item['execution_error']}")
        else:
            st.info("No SQL was generated for this question.")

        m = st.columns(4)
        m[0].metric("Retries", item["retries"])
        m[1].metric("SQL attempts", f"{item['sql_attempts']} / {MAX_SQL_ATTEMPTS}")
        m[2].metric("Latency", format_latency(item["latency_ms"]))
        m[3].metric("DuckDB", format_latency(item["db_ms"]))
        guard = (
            f"Guardrail: `{item['guardrail_type']}`" + (" · LIMIT injected" if item["limit_injected"] else "")
            if item["guardrail_type"]
            else "Guardrail: not reached"
        )
        st.caption(
            f"{guard}  \nProvider: {item['provider']} · `{item['model']}` · "
            f"query #{item['query_index']} at {item['timestamp']}"
        )
        if len(item["attempts"]) > 1:
            # Expanders cannot nest, so history entries use a plain container.
            box = (
                st.container(border=True)
                if nested
                else st.expander(f"All {len(item['attempts'])} SQL attempts")
            )
            with box:
                if nested:
                    st.caption(f"All {len(item['attempts'])} SQL attempts")
                for a in item["attempts"]:
                    mark = "OK" if a["success"] else "FAILED"
                    st.markdown(f"**Attempt {a['attempt']}** · {mark} · `{a['guardrail_type']}`")
                    if a["sql"]:
                        st.code(a["sql"], language="sql")
                    if a["error"]:
                        st.caption(a["error"])

    with right_col:
        st.markdown("**Result**")
        df: pd.DataFrame | None = item["df"]
        if df is None:
            st.info("No result table: no query completed successfully.")
            return
        if df.empty:
            st.info("The query ran successfully but returned no rows.")
        elif df.shape == (1, 1):
            st.metric(str(df.columns[0]), str(df.iat[0, 0]))
        st.dataframe(df, width="stretch", hide_index=True)
        note = f"{len(df):,} row{'s' if len(df) != 1 else ''} · {len(df.columns)} columns"
        if item["truncated"]:
            note += " · truncated by the row cap"
        st.caption(note)
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="query_results.csv",
            mime="text/csv",
            key=f"download_{rid}",
            icon=":material/download:",
        )
        if chart_eligible(df):
            render_chart_controls(item)
        elif len(df) > 0:
            st.caption("Charts need at least two rows and one numeric column.")


def render_history(history: list[dict[str, Any]]) -> None:
    earlier = history[:-1]
    if not earlier:
        return
    st.subheader(f"Session history · {len(earlier)} earlier quer{'y' if len(earlier) == 1 else 'ies'}")
    for item in reversed(earlier):
        label, _, _ = STATUS_LABELS.get(item["status"], (item["status"], "", ""))
        title = (
            f"#{item['query_index']} · {item['timestamp']} · {label} · "
            f"{format_latency(item['latency_ms'])} · {item['question'][:90]}"
        )
        with st.expander(title):
            render_result(item, nested=True)


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout="wide", page_icon=":material/query_stats:")
    init_state()
    settings = load_settings()
    ss = st.session_state

    provider = None
    try:
        provider = get_provider(settings)
        problem = check_ollama(provider, settings["host"])
    except Exception as exc:  # e.g. the ollama package is missing
        problem = scrub(f"Could not start the Ollama client: {type(exc).__name__}: {exc}", settings["host"])

    with st.sidebar:
        st.title("Settings")
        render_sidebar_provider(settings, problem)
        st.divider()
        st.subheader("Data")
        uploads = st.file_uploader(
            "Upload CSV, Parquet, JSON or SQLite files",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
            key="uploads",
            help="Files are copied into a private temporary folder under generated names. "
            "Without uploads, the default data folder (data/sample) is used.",
        )

    bundle = ensure_bundle(list(uploads or []), default_data_path(settings))

    with st.sidebar:
        st.divider()
        render_sidebar_tables(bundle)
        st.divider()
        st.button("Clear history and conversation", on_click=_clear_history, width="stretch")

    st.title(PAGE_TITLE)
    st.caption("Local Ollama writes the SQL · sqlglot guardrails approve it · DuckDB runs it read-only")
    kpi_slot = st.container()

    if bundle.get("error"):
        with kpi_slot:
            render_kpis(bundle, settings, ss["history"])
        st.warning(bundle["error"], icon=":material/database_off:")
        for skipped in bundle.get("skipped", []):
            st.caption(f"Skipped upload: {skipped}")
        return

    render_explorer(bundle)
    st.divider()
    render_question_bar(bundle)

    pending = ss.get("pending_question")
    ss["pending_question"] = None
    if pending:
        if provider is None:
            ss["query_index"] += 1
            item = build_error_item(
                query_index=ss["query_index"], question=pending, provider_label=PROVIDER_LABEL,
                model=settings["model"], status="provider_unavailable", message=problem or "Ollama unavailable.",
            )
        else:
            with st.spinner(f"Ollama ({settings['model']}) is writing SQL and DuckDB is running it..."):
                item = run_question(pending, bundle, provider, settings)
        append_history(ss["history"], item)

    with kpi_slot:
        render_kpis(bundle, settings, ss["history"])

    if ss["history"]:
        st.divider()
        st.subheader("Latest result")
        render_result(ss["history"][-1])
        render_history(ss["history"])


if __name__ == "__main__":
    main()
