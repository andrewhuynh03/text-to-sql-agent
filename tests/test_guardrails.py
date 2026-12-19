"""Unit tests for src.guardrails.

These tests use a synthetic catalog (and a tiny synthetic dataset for the
integration checks), so they do not depend on any table or column names
from the bundled sample data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import guardrails as g  # noqa: E402
from src.db import DataCatalog  # noqa: E402
from src.guardrails import validate_sql  # noqa: E402

CATALOG = ["widgets", "makers", "events"]
REQUIRED_KEYS = {
    "allowed",
    "normalized_sql",
    "reason",
    "guardrail_type",
    "tables_referenced",
    "limit_injected",
}


def ok(sql: str, **kw):
    result = validate_sql(sql, CATALOG, **kw)
    assert result.allowed, f"expected allowed, got {result.guardrail_type}: {result.reason}"
    assert result.guardrail_type == g.PASSED
    return result


def blocked(sql: str, guardrail_type: str | None = None):
    result = validate_sql(sql, CATALOG)
    assert not result.allowed, f"expected blocked: {sql!r}"
    assert result.normalized_sql is None
    assert result.reason
    if guardrail_type is not None:
        assert result.guardrail_type == guardrail_type, result.reason
    return result


# --------------------------------------------------------------------------- #
# Result structure
# --------------------------------------------------------------------------- #


def test_result_dict_has_required_fields():
    assert REQUIRED_KEYS <= set(validate_sql("SELECT * FROM widgets", CATALOG).to_dict())
    assert REQUIRED_KEYS <= set(validate_sql("DROP TABLE widgets", CATALOG).to_dict())


# --------------------------------------------------------------------------- #
# Valid queries
# --------------------------------------------------------------------------- #


def test_valid_select():
    r = ok("SELECT id, name FROM widgets WHERE price > 10 ORDER BY price DESC")
    assert r.tables_referenced == ["widgets"]
    assert r.normalized_sql.upper().startswith("SELECT")


def test_valid_select_with_join_aggregation_and_subquery():
    r = ok(
        "SELECT m.name, COUNT(*) AS n, AVG(w.price) FROM widgets w "
        "JOIN makers m ON w.maker_id = m.id "
        "WHERE w.id IN (SELECT widget_id FROM events) "
        "GROUP BY m.name HAVING COUNT(*) > 1 ORDER BY n DESC"
    )
    assert r.tables_referenced == ["events", "makers", "widgets"]


def test_valid_with_select():
    r = ok(
        "WITH top AS (SELECT maker_id, SUM(price) AS total FROM widgets GROUP BY maker_id) "
        "SELECT * FROM top ORDER BY total DESC"
    )
    # CTE names are not base tables
    assert r.tables_referenced == ["widgets"]


def test_valid_union_of_selects():
    r = ok("SELECT id FROM widgets UNION ALL SELECT id FROM makers")
    assert r.tables_referenced == ["makers", "widgets"]
    assert r.limit_injected


def test_trailing_semicolon_is_single_statement():
    ok("SELECT * FROM widgets;")


def test_table_names_are_case_insensitive():
    r = ok('SELECT * FROM WIDGETS JOIN "Makers" ON 1=1')
    assert r.tables_referenced == ["makers", "widgets"]


def test_main_schema_qualification_allowed():
    ok("SELECT * FROM main.widgets")


def test_harmless_table_function_allowed():
    ok("SELECT * FROM range(5)")


def test_keywords_and_slashes_inside_string_literals_are_allowed():
    ok("SELECT * FROM widgets WHERE name = 'AC/DC' OR note = 'drop; delete; copy'")


def test_keyword_as_quoted_identifier_is_allowed():
    ok('SELECT "update", "load" FROM events')


# --------------------------------------------------------------------------- #
# LIMIT handling
# --------------------------------------------------------------------------- #


def test_limit_injected_when_missing():
    r = ok("SELECT * FROM widgets")
    assert r.limit_injected is True
    assert r.normalized_sql.rstrip().upper().endswith("LIMIT 50")


def test_limit_injected_on_with_query():
    r = ok("WITH x AS (SELECT * FROM widgets) SELECT * FROM x")
    assert r.limit_injected
    assert "LIMIT 50" in r.normalized_sql.upper()


def test_inner_limit_does_not_count_as_outer_limit():
    r = ok("SELECT * FROM (SELECT * FROM widgets LIMIT 5) AS s")
    assert r.limit_injected
    assert r.normalized_sql.upper().count("LIMIT") == 2


def test_existing_lower_limit_preserved():
    r = ok("SELECT * FROM widgets LIMIT 7")
    assert r.limit_injected is False and r.limit_capped is False
    assert "LIMIT 7" in r.normalized_sql.upper()
    assert "LIMIT 50" not in r.normalized_sql.upper()


def test_limit_equal_to_max_preserved():
    r = ok("SELECT * FROM widgets LIMIT 50")
    assert not r.limit_injected and not r.limit_capped


def test_limit_zero_preserved():
    assert "LIMIT 0" in ok("SELECT * FROM widgets LIMIT 0").normalized_sql.upper()


def test_higher_limit_is_capped_never_increased():
    r = ok("SELECT * FROM widgets LIMIT 100000")
    assert r.limit_capped and not r.limit_injected
    assert "LIMIT 50" in r.normalized_sql.upper()
    assert "100000" not in r.normalized_sql


def test_offset_preserved_when_limit_capped():
    r = ok("SELECT * FROM widgets LIMIT 500 OFFSET 20")
    assert "LIMIT 50" in r.normalized_sql.upper()
    assert "OFFSET 20" in r.normalized_sql.upper()


def test_fetch_first_lower_limit_preserved():
    r = ok("SELECT * FROM widgets FETCH FIRST 5 ROWS ONLY")
    assert not r.limit_injected and not r.limit_capped


def test_custom_max_rows():
    r = ok("SELECT * FROM widgets", max_rows=10)
    assert "LIMIT 10" in r.normalized_sql.upper()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM widgets LIMIT 5 + 5",
        "SELECT * FROM widgets LIMIT 10%",
        "SELECT * FROM widgets LIMIT (SELECT COUNT(*) FROM makers)",
    ],
)
def test_non_literal_limit_rejected(sql):
    blocked(sql, g.INVALID_LIMIT)


# --------------------------------------------------------------------------- #
# Malformed / empty / multiple statements
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("sql", ["", "   ", "\n\t"])
def test_empty_query(sql):
    blocked(sql, g.EMPTY_QUERY)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT FROM WHERE",
        "SELEC * FROM widgets",
        "SELECT * FROM widgets WHERE (price > 1",
        "SELECT 'unterminated FROM widgets",
    ],
)
def test_malformed_sql(sql):
    r = validate_sql(sql, CATALOG)
    assert not r.allowed
    assert r.guardrail_type in {g.MALFORMED_SQL, g.NON_SELECT_STATEMENT}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; SELECT 2",
        "SELECT * FROM widgets; DROP TABLE widgets",
        "SELECT * FROM widgets;DELETE FROM widgets;",
    ],
)
def test_multiple_statements(sql):
    blocked(sql, g.MULTIPLE_STATEMENTS)


# --------------------------------------------------------------------------- #
# DDL / DML / system operations
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE widgets",
        "DROP VIEW widgets",
        "DELETE FROM widgets",
        "DELETE FROM widgets WHERE id = 1",
        "UPDATE widgets SET price = 0",
        "INSERT INTO widgets VALUES (1, 'x', 2)",
        "INSERT OR REPLACE INTO widgets VALUES (1)",
        "REPLACE INTO widgets VALUES (1)",
        "ALTER TABLE widgets ADD COLUMN y INT",
        "CREATE TABLE t AS SELECT * FROM widgets",
        "CREATE VIEW v AS SELECT * FROM widgets",
        "CREATE OR REPLACE TABLE widgets AS SELECT 1",
        "TRUNCATE widgets",
        "MERGE INTO widgets USING makers ON widgets.id = makers.id WHEN MATCHED THEN DELETE",
        "GRANT SELECT ON widgets TO someone",
        "REVOKE SELECT ON widgets FROM someone",
        "SET threads = 1",
        "SET enable_external_access = true",
        "RESET threads",
        "USE main",
        "PRAGMA table_info('widgets')",
        "BEGIN TRANSACTION",
        "COMMIT",
        "ROLLBACK",
        "CALL some_procedure()",
        "DESCRIBE widgets",
        "SHOW TABLES",
        "CHECKPOINT",
        "VACUUM",
    ],
)
def test_ddl_dml_and_system_statements_rejected(sql):
    r = validate_sql(sql, CATALOG)
    assert not r.allowed, sql
    assert r.normalized_sql is None
    assert r.guardrail_type in {g.NON_SELECT_STATEMENT, g.FORBIDDEN_OPERATION}, (sql, r.guardrail_type, r.reason)


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH 'other.db' AS other",
        "ATTACH DATABASE '/tmp/x.duckdb' AS x",
        "ATTACH 'x.sqlite' (TYPE sqlite)",
        "DETACH other",
    ],
)
def test_attach_detach_rejected(sql):
    r = validate_sql(sql, CATALOG)
    assert not r.allowed
    assert r.guardrail_type == g.NON_SELECT_STATEMENT, r.reason
    assert ("ATTACH" if sql.startswith("ATTACH") else "DETACH") in r.reason


@pytest.mark.parametrize(
    "sql",
    [
        "COPY widgets TO 'out.csv'",
        "COPY (SELECT * FROM widgets) TO 'out.parquet' (FORMAT parquet)",
        "COPY widgets FROM 'in.csv'",
        "EXPORT DATABASE 'dump'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "INSTALL sqlite; LOAD sqlite",
    ],
)
def test_copy_export_install_load_rejected(sql):
    r = validate_sql(sql, CATALOG)
    assert not r.allowed
    assert r.normalized_sql is None
    assert r.guardrail_type in {g.NON_SELECT_STATEMENT, g.MULTIPLE_STATEMENTS}, r.reason


def test_data_modifying_cte_rejected():
    blocked(
        "WITH gone AS (DELETE FROM widgets RETURNING *) SELECT * FROM gone",
        g.FORBIDDEN_OPERATION,
    )


def test_select_into_rejected():
    blocked("SELECT * INTO backup FROM widgets", g.FORBIDDEN_OPERATION)


# --------------------------------------------------------------------------- #
# Unknown tables
# --------------------------------------------------------------------------- #


def test_unknown_table():
    r = blocked("SELECT * FROM secrets", g.UNKNOWN_TABLE)
    assert "secrets" in r.reason
    assert "widgets" in r.reason  # error lists available tables for self-correction


def test_unknown_table_in_join():
    blocked("SELECT * FROM widgets JOIN nope ON widgets.id = nope.id", g.UNKNOWN_TABLE)


def test_unknown_table_in_subquery():
    blocked("SELECT * FROM widgets WHERE id IN (SELECT id FROM hidden)", g.UNKNOWN_TABLE)


def test_unknown_table_in_cte_body():
    blocked("WITH x AS (SELECT * FROM hidden) SELECT * FROM x", g.UNKNOWN_TABLE)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM other_db.main.widgets",
        "SELECT * FROM sqlite_master",
    ],
)
def test_system_and_qualified_tables_rejected(sql):
    blocked(sql, g.UNKNOWN_TABLE)


def test_empty_catalog_rejects_everything_table_based():
    r = validate_sql("SELECT * FROM widgets", [])
    assert not r.allowed and r.guardrail_type == g.UNKNOWN_TABLE


# --------------------------------------------------------------------------- #
# Raw file readers and filesystem paths
# --------------------------------------------------------------------------- #


def test_read_csv_rejected():
    blocked("SELECT * FROM read_csv('/etc/passwd')", g.DANGEROUS_FUNCTION)


def test_read_parquet_rejected():
    blocked("SELECT * FROM read_parquet('data/*.parquet')", g.DANGEROUS_FUNCTION)


def test_glob_rejected():
    blocked("SELECT * FROM glob('**/*')", g.DANGEROUS_FUNCTION)


def test_sqlite_scan_rejected():
    blocked("SELECT * FROM sqlite_scan('db.sqlite', 'users')", g.DANGEROUS_FUNCTION)


@pytest.mark.parametrize(
    "func",
    [
        "read_csv_auto",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "parquet_scan",
        "read_blob",
        "read_text",
        "read_file",
        "query",
        "query_table",
    ],
)
def test_other_file_readers_rejected(func):
    blocked(f"SELECT * FROM {func}('anything')", g.DANGEROUS_FUNCTION)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT write_csv('x')",
        "SELECT http_get('https://example.com')",
        "SELECT http_post('https://example.com', 'body')",
        "SELECT getenv('ANTHROPIC_API_KEY')",
        "SELECT current_setting('allowed_paths')",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM pragma_table_info('widgets')",
    ],
)
def test_network_system_and_writer_functions_rejected(sql):
    blocked(sql, g.DANGEROUS_FUNCTION)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM READ_CSV('x.csv')",
        "SELECT * FROM Read_Parquet('x.parquet')",
        "SELECT * FROM read_csv /* hidden */ ('x.csv')",
        "SELECT (SELECT COUNT(*) FROM read_csv('x.csv')) AS n FROM widgets",
        "SELECT * FROM widgets WHERE name IN (SELECT content FROM read_text('notes.txt'))",
        "WITH f AS (SELECT * FROM glob('*')) SELECT * FROM f",
        "SELECT * FROM widgets UNION ALL SELECT * FROM read_json('x.json')",
    ],
)
def test_reader_obfuscation_and_nesting_rejected(sql):
    blocked(sql, g.DANGEROUS_FUNCTION)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM 'data.csv'",
        "SELECT * FROM 'C:\\secret\\data.parquet'",
        "SELECT * FROM '/etc/passwd'",
        'SELECT * FROM "../outside/file.json"',
    ],
)
def test_raw_file_path_as_table_rejected(sql):
    blocked(sql, g.FILESYSTEM_PATH)


@pytest.mark.parametrize(
    "literal",
    ["/etc/passwd", "C:\\Users\\x\\file", "../secret", "https://example.com/x", "file:///x", "dump.sqlite"],
)
def test_path_like_string_literals_rejected(literal):
    blocked(f"SELECT '{literal}' AS p FROM widgets", g.FILESYSTEM_PATH)


# --------------------------------------------------------------------------- #
# Raw-pattern defense in depth (unit level)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; ATTACH 'x'",
        "SELECT 1 FROM widgets -- comment\n; DROP TABLE widgets",
        "INSTALL httpfs",
        "select * from widgets where id = 1 ; copy widgets to 'x'",
    ],
)
def test_raw_pattern_scan_flags_dangerous_text(sql):
    assert g._raw_pattern_violation(sql) is not None


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM widgets WHERE note = 'please drop by; update later'",
        'SELECT "insert" FROM events',
        "SELECT created_at, updated_by FROM events",
        "SELECT * FROM widgets -- trailing comment mentioning delete",
    ],
)
def test_raw_pattern_scan_allows_benign_text(sql):
    assert g._raw_pattern_violation(sql) is None


# --------------------------------------------------------------------------- #
# Integration: normalized SQL runs on a real (synthetic) DuckDB catalog
# --------------------------------------------------------------------------- #


@pytest.fixture()
def synthetic_catalog(tmp_path):
    (tmp_path / "Parts List.csv").write_text(
        "part_id,label,qty\n" + "".join(f"{i},p{i},{i * 2}\n" for i in range(1, 121)),
        encoding="utf-8",
    )
    (tmp_path / "2024-suppliers.csv").write_text(
        "supplier_id,part_id\n1,1\n2,2\n3,3\n", encoding="utf-8"
    )
    cat = DataCatalog(tmp_path)
    yield cat
    cat.close()


def test_validated_sql_executes_and_respects_injected_limit(synthetic_catalog):
    tables = synthetic_catalog.table_names()
    biggest = max(synthetic_catalog.list_tables(), key=lambda t: t["row_count"])["table"]
    r = validate_sql(f'SELECT * FROM "{biggest}"', tables)
    assert r.allowed and r.limit_injected
    result = synthetic_catalog.execute_query(r.normalized_sql)
    assert result.row_count == g.DEFAULT_MAX_ROWS


def test_validated_join_executes(synthetic_catalog):
    a, b = synthetic_catalog.table_names()
    col_a = synthetic_catalog.get_table_schema(a)["columns"]
    col_b = synthetic_catalog.get_table_schema(b)["columns"]
    shared = sorted({c["name"] for c in col_a} & {c["name"] for c in col_b})
    assert shared, "fixture should share a join column"
    key = shared[0]
    r = validate_sql(f'SELECT COUNT(*) AS n FROM "{a}" x JOIN "{b}" y ON x."{key}" = y."{key}"', tables := [a, b])
    assert r.allowed and r.tables_referenced == sorted(tables)
    assert synthetic_catalog.execute_query(r.normalized_sql).rows[0][0] == 3


def test_sandbox_blocks_file_access_even_without_guardrails(synthetic_catalog):
    with pytest.raises(duckdb.Error):
        synthetic_catalog.execute_query(f"SELECT * FROM read_csv('{Path(__file__).as_posix()}')")
    with pytest.raises(duckdb.Error):
        synthetic_catalog.execute_query("SET enable_external_access = true")


def test_guardrails_against_bundled_sample_catalog():
    """Uses whatever tables the bundled sample data has; no names hardcoded."""
    sample = ROOT / "data" / "sample"
    if not any(sample.glob("*.csv")):
        pytest.skip("sample data not downloaded")
    with DataCatalog(sample) as cat:
        names = cat.table_names()
        for name in names:
            r = validate_sql(f'SELECT * FROM "{name}"', names)
            assert r.allowed and r.tables_referenced == [name]
            assert cat.execute_query(r.normalized_sql).row_count <= g.DEFAULT_MAX_ROWS
        assert not validate_sql(f'DROP TABLE "{names[0]}"', names).allowed
