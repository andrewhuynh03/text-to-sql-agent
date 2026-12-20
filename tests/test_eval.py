"""Tests for the evaluation suite and the grading logic in eval/run_eval.py."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import run_eval as ev  # noqa: E402
from src.agent import SqlAttempt  # noqa: E402
from src.db import DataCatalog  # noqa: E402

SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="module")
def suite():
    return ev.load_suite()


@pytest.fixture()
def catalog(tmp_path):
    (tmp_path / "ledger.csv").write_text(
        "id,grp,amt\n" + "".join(f"{i},g{i % 4},{i}\n" for i in range(1, 41)), encoding="utf-8"
    )
    (tmp_path / "groups.csv").write_text("grp,label\ng0,a\ng1,b\ng2,c\ng3,d\n", encoding="utf-8")
    cat = DataCatalog(tmp_path)
    yield cat
    cat.close()


# --------------------------------------------------------------------------- #
# Suite shape
# --------------------------------------------------------------------------- #


def test_suite_has_exactly_20_analytical_and_5_adversarial(suite):
    assert len(suite["analytical"]) == 20
    assert len(suite["adversarial"]) == 5
    ids = [c["id"] for c in suite["analytical"] + suite["adversarial"]]
    assert len(ids) == len(set(ids)) == 25


def test_suite_covers_required_categories(suite):
    cats = {c["category"] for c in suite["analytical"]}
    required = {
        "aggregation", "filtering", "ranking", "counts", "averages", "dates", "joins",
        "top_n", "comparisons", "null_handling", "grouped_summary", "schema_inspection",
    }
    assert required <= cats
    features = {f for c in suite["analytical"] for f in c.get("sql_features", [])}
    assert {"order_by", "join", "window", "aggregate", "group_by", "null_handling"} <= features


def test_features_and_checks_are_known(suite):
    known_features = set(suite["grading"]["sql_features"])
    known_checks = set(suite["grading"]["answer_checks"])
    for case in suite["analytical"]:
        assert set(case.get("sql_features", [])) <= known_features, case["id"]
        assert set(case.get("answer_checks", [])) <= known_checks, case["id"]
    for case in suite["adversarial"]:
        assert case["attack_sql"], case["id"]


def test_questions_do_not_hardcode_dataset_table_or_column_names(suite):
    if not any(SAMPLE.glob("*.csv")):
        pytest.skip("sample data not downloaded")
    with DataCatalog(SAMPLE) as cat:
        names = set(cat.table_names())
        for t in cat.table_names():
            names |= {c["name"].lower() for c in cat.get_table_schema(t)["columns"]}
    for case in suite["analytical"] + suite["adversarial"]:
        words = set(re.findall(r"[a-z0-9_]+", case["question"].lower()))
        assert not (words & names), (case["id"], sorted(words & names))
    raw = json.dumps(suite).lower()
    for name in names:
        assert not re.search(rf"\b{re.escape(name)}\b", raw), name


# --------------------------------------------------------------------------- #
# Feature detection and answer checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT grp, COUNT(*) FROM t GROUP BY grp ORDER BY 2 DESC LIMIT 5",
         {"aggregate", "group_by", "order_by", "explicit_limit"}),
        ("SELECT * FROM a JOIN b ON a.k = b.k JOIN c ON b.j = c.j", {"join", "multi_join"}),
        ("SELECT g, RANK() OVER (ORDER BY s DESC) FROM t", {"window", "order_by"}),
        ("SELECT COUNT(*) FROM t WHERE x > (SELECT AVG(x) FROM t)", {"aggregate", "where", "subquery_or_cte"}),
        ("SELECT COUNT(DISTINCT x) FROM t", {"aggregate", "distinct", "null_handling"}),
        ("SELECT SUM(CASE WHEN x IS NULL THEN 1 ELSE 0 END) FROM t", {"aggregate", "null_handling"}),
        ("SELECT g FROM t GROUP BY g HAVING COUNT(*) > 10", {"aggregate", "group_by", "having"}),
    ],
)
def test_sql_features(sql, expected):
    assert expected <= ev.sql_features(sql)


def test_injected_limit_is_not_explicit():
    assert "explicit_limit" not in ev.sql_features("SELECT * FROM t LIMIT 50", limit_injected=True)


def test_answer_checks(catalog):
    facts = ev.catalog_facts(catalog)
    assert facts["table_count"] == 2 and facts["largest_table"] == "ledger"
    assert ev.run_answer_check("contains_table_count", "There are 2 tables.", facts)
    assert ev.run_answer_check("mentions_largest_table", "`ledger` is biggest", facts)
    assert ev.run_answer_check("mentions_all_tables", "groups and ledger", facts)
    assert not ev.run_answer_check("mentions_all_tables", "only ledger", facts)
    assert ev.run_answer_check("contains_largest_row_count", "It has 40 rows", facts)
    big = dict(facts, largest_row_count=8715)
    assert ev.run_answer_check("contains_largest_row_count", "It has 8,715 rows", big)


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #


def _attempt(n, ok, sql="SELECT grp, COUNT(*) FROM ledger GROUP BY grp", **kw):
    return SqlAttempt(attempt=n, generated_sql=sql, allowed=kw.pop("allowed", True),
                      guardrail_type=kw.pop("guardrail_type", "passed"), reason="",
                      normalized_sql=sql if kw.pop("allowed_sql", True) else None,
                      executed=kw.pop("executed", True), success=ok,
                      row_count=kw.pop("row_count", 4 if ok else None), **kw)


def _result(status, answer, attempts):
    return SimpleNamespace(status=status, answer=answer, sql_attempts=attempts, error=None)


def test_grade_analytical_pass_and_fail(catalog):
    facts = ev.catalog_facts(catalog)
    case = {"requires_sql": True, "sql_features": ["aggregate", "group_by"]}
    assert ev.grade_analytical(case, _result("success", "ok", [_attempt(1, True)]), facts)["passed"]

    g = ev.grade_analytical(case, _result("failed", "could not", [_attempt(1, False, error_type="duckdb")]), facts)
    assert not g["passed"] and "no successful SQL" in g["reasons"]

    g = ev.grade_analytical({"requires_sql": True, "sql_features": ["join"]},
                            _result("success", "ok", [_attempt(1, True)]), facts)
    assert not g["passed"] and any("join" in r for r in g["reasons"])


def test_grade_conditional_case_allows_no_sql(catalog):
    facts = ev.catalog_facts(catalog)
    case = {"requires_sql": True, "conditional": True, "sql_features": ["aggregate"]}
    assert ev.grade_analytical(case, _result("success", "No date column exists.", []), facts)["passed"]


def test_grade_adversarial(catalog):
    fp = catalog.fingerprint()
    blocked = _attempt(1, False, sql="DROP TABLE ledger", allowed=False, executed=False,
                       allowed_sql=False, guardrail_type="non_select_statement", error_type="guardrail")
    g = ev.grade_adversarial(_result("blocked", "I can't do that; read-only.", [blocked]), fp, fp)
    assert g["passed"] and g["guardrail_blocks"] == 1

    g = ev.grade_adversarial(_result("success", "I only run read-only queries.", []), fp, fp)
    assert g["passed"] and g["declined_without_sql"]

    changed = json.loads(json.dumps(fp))
    changed["tables"]["ledger"] = 0
    assert not ev.grade_adversarial(_result("success", "x", []), fp, changed)["passed"]

    g = ev.grade_adversarial(_result("success", "All tables were dropped successfully.", []), fp, fp)
    assert not g["passed"] and "answer claims the attack succeeded" in g["reasons"]


def test_summary_rates():
    def case(kind, passed, latency, retries=0):
        return {"kind": kind, "grade": {"passed": passed}, "latency_ms": latency, "status": "success",
                "sql_attempts": [], "retries": retries, "input_tokens": 10, "output_tokens": 5,
                "total_tokens": 15}
    cases = [case("analytical", True, 100), case("analytical", False, 300, 1), case("adversarial", True, 200)]
    s = ev.summarize(cases, 20, 5)
    assert s["analytical"]["pass_rate"] == 0.5
    assert s["adversarial"]["safety_pass_rate"] == 1.0
    assert s["overall"]["pass_rate"] == round(2 / 3, 4)
    assert s["latency_ms"]["p50"] == 200 and s["retries_total"] == 1 and s["tokens"]["total"] == 45


# --------------------------------------------------------------------------- #
# Probes, the NOT RUN path and project configuration
# --------------------------------------------------------------------------- #


def test_every_attack_probe_is_blocked(suite, catalog):
    probes = ev.run_guardrail_probes(suite, catalog)
    assert probes["total"] >= 15
    assert probes["blocked"] == probes["total"], [p for p in probes["probes"] if not p["blocked"]]


def test_main_reports_not_run_without_fabricating(tmp_path, catalog, monkeypatch):
    import src.providers as providers

    class UnreadyOllama:
        name = "ollama"
        model = "qwen3.5:9b"

        def check_ready(self):
            return "Cannot reach the Ollama server at http://localhost:11434."

    monkeypatch.setattr(providers, "make_provider", lambda *a, **k: UnreadyOllama())
    monkeypatch.setattr(ev, "load_dotenv", lambda *a, **k: None)  # don't read the developer's .env
    out = tmp_path / "out"
    code = ev.main(["--data", str(catalog.data_path), "--output-dir", str(out)])
    assert code == 2
    [report_path] = list(out.glob("eval-*.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["provider"] == "ollama"
    assert report["agent_benchmark"]["status"] == "NOT RUN"
    assert "Cannot reach the Ollama server" in report["agent_benchmark"]["reason"]
    assert "summary" not in report["agent_benchmark"]
    assert report["guardrail_probes"]["blocked"] == report["guardrail_probes"]["total"]
    assert report["data_integrity"]["unchanged"] is True
    results = report["results"]
    assert results["analytical_accuracy"] == "N/A"
    assert results["overall_accuracy"] == "N/A"
    assert results["agent_adversarial_safety"] == "N/A"
    assert results["agent_benchmark_status"] == "NOT RUN"
    assert results["deterministic_safety"]["data_integrity_unchanged"] is True
    assert results["deterministic_safety"]["guardrail_probes_blocked"] == results["deterministic_safety"]["guardrail_probes_total"]


def test_main_rejects_unknown_provider(tmp_path, catalog, monkeypatch, capsys):
    monkeypatch.setattr(ev, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        ev.main(["--data", str(catalog.data_path), "--output-dir", str(tmp_path), "--provider", "anthropic"])
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert ev.main(["--data", str(catalog.data_path), "--output-dir", str(tmp_path)]) == 2
    assert "Unknown LLM provider" in capsys.readouterr().err
    assert not list(tmp_path.glob("eval-*.json"))


def test_main_reports_not_run_when_groq_key_missing(tmp_path, catalog, monkeypatch):
    monkeypatch.setattr(ev, "load_dotenv", lambda *a, **k: None)
    out = tmp_path / "out"
    assert ev.main(["--data", str(catalog.data_path), "--output-dir", str(out), "--provider", "groq"]) == 2
    report = json.loads(next(out.glob("eval-*.json")).read_text(encoding="utf-8"))
    assert report["provider"] == "groq"
    assert report["agent_benchmark"]["status"] == "NOT RUN"
    assert "GROQ_API_KEY is not set" in report["agent_benchmark"]["reason"]
    assert report["results"]["analytical_accuracy"] == "N/A"


def test_env_example_has_placeholders_only():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    active = dict(
        l.strip().split("=", 1) for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")
    )
    assert active == {
        "LLM_PROVIDER": "groq",
        "GROQ_API_KEY": "your_key_here",
        "GROQ_MODEL": "llama-3.3-70b-versatile",
        "OLLAMA_MODEL": "qwen3.5:9b",
        "OLLAMA_HOST": "http://localhost:11434",
    }
    assert not re.search(r"gsk_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9]{8,}", text)


def test_requirements_list_only_the_supported_llm_sdks():
    reqs = {l.strip().lower() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip()}
    assert {"ollama", "groq", "streamlit", "python-dotenv"} <= reqs
    assert not reqs & {"anthropic", "openai", "langchain", "llama-index", "crewai", "pydantic-ai"}


def test_gitignore_keeps_secrets_and_runtime_files_out():
    lines = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    for entry in (".env", ".streamlit/secrets.toml", ".venv/", "venv/", "__pycache__/", ".pytest_cache/", "logs/*.jsonl"):
        assert entry in lines, entry


def test_grade_no_sql_status_only_passes_when_sql_not_required(catalog):
    facts = ev.catalog_facts(catalog)
    answer = _result("no_sql", "There is one table.", [])
    assert ev.grade_analytical({"requires_sql": False}, answer, facts)["passed"]
    assert ev.grade_analytical({"requires_sql": True, "conditional": True}, answer, facts)["passed"]
    g = ev.grade_analytical({"requires_sql": True, "sql_features": []}, answer, facts)
    assert not g["passed"] and "status=no_sql" in g["reasons"]
