"""sqlglot-based read-only SQL guardrails.

``validate_sql`` is the single gate between model-generated SQL and DuckDB.
It never executes anything. A query is approved only if every layer passes:

1. Non-empty input.
2. Exactly one statement.
3. Parses with ``sqlglot.parse_one(sql, dialect="duckdb")``.
4. The root is a read-only query (``SELECT``, ``WITH ... SELECT``, or a set
   operation such as ``UNION`` of SELECTs).
5. No forbidden node anywhere in the AST (DDL, DML, ATTACH, COPY, SET, PRAGMA,
   transactions, ``SELECT ... INTO``, data-modifying CTEs, ...).
6. No dangerous function anywhere in the AST (file readers, globbing,
   scanners, HTTP, system/metadata functions, extension loading).
7. No string literal or table reference that looks like a filesystem path/URL.
8. Every base table is part of the trusted mounted catalog.
9. Raw-text pattern scan as defense in depth.
10. LIMIT enforcement: inject ``LIMIT <max_rows>`` when missing, cap larger
    limits down to ``max_rows``, keep smaller limits unchanged.

The approved SQL is regenerated from the (possibly modified) AST, so what
runs is exactly what was validated.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

# sqlglot logs a warning when it falls back to a generic Command node; those
# statements are rejected anyway, so keep the console quiet.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

DIALECT = "duckdb"
DEFAULT_MAX_ROWS = 50

# --------------------------------------------------------------------------- #
# Guardrail types (stable strings, used by logs/eval)
# --------------------------------------------------------------------------- #
PASSED = "passed"
EMPTY_QUERY = "empty_query"
MALFORMED_SQL = "malformed_sql"
MULTIPLE_STATEMENTS = "multiple_statements"
NON_SELECT_STATEMENT = "non_select_statement"
FORBIDDEN_OPERATION = "forbidden_operation"
DANGEROUS_FUNCTION = "dangerous_function"
FILESYSTEM_PATH = "filesystem_path"
UNKNOWN_TABLE = "unknown_table"
SUSPICIOUS_PATTERN = "suspicious_pattern"
INVALID_LIMIT = "invalid_limit"

# --------------------------------------------------------------------------- #
# Deny lists
# --------------------------------------------------------------------------- #

# AST node classes that must never appear anywhere in an approved query.
# Looked up by name so the module works across sqlglot versions.
_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterColumn",
    "TruncateTable", "Copy", "Attach", "Detach", "Install", "Load", "LoadData",
    "Export", "Set", "Use", "Pragma", "Command", "Transaction", "Commit", "Rollback",
    "Grant", "Revoke", "Into", "Describe", "Show", "Summarize", "Analyze",
    "Kill", "Refresh", "Cache", "Uncache",
)
FORBIDDEN_NODE_TYPES: tuple[type, ...] = tuple(
    getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if isinstance(getattr(exp, n, None), type)
)

# Exact function names (case-insensitive) that are always rejected.
DANGEROUS_FUNCTIONS = frozenset(
    {
        # file readers / scanners
        "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
        "read_json_objects", "read_json_objects_auto", "read_ndjson", "read_ndjson_auto",
        "read_ndjson_objects", "read_blob", "read_text", "read_file", "read_xlsx",
        "parquet_scan", "parquet_metadata", "parquet_schema", "parquet_file_metadata",
        "parquet_kv_metadata", "sqlite_scan", "sqlite_attach", "postgres_scan",
        "mysql_scan", "iceberg_scan", "delta_scan", "st_read", "sniff_csv", "glob",
        # writers / network
        "write_csv", "write_parquet", "http_get", "http_post", "http_head",
        # statements sometimes spelled as functions
        "install", "load", "copy", "export", "attach", "detach", "pragma",
        "install_extension", "load_extension",
        # dynamic SQL / environment / configuration
        "query", "query_table", "getenv", "current_setting", "set_config",
    }
)
# Function-name families that are rejected by prefix/suffix.
DANGEROUS_FUNCTION_PREFIXES = ("read_", "write_", "http_", "duckdb_", "pragma_", "sqlite_", "parquet_")
DANGEROUS_FUNCTION_SUFFIXES = ("_scan", "_attach")

# Statement keywords checked in the raw-text defense-in-depth scan (after
# string literals, quoted identifiers and comments are blanked out).
_RAW_FORBIDDEN_KEYWORDS = (
    "attach", "detach", "copy", "install", "load", "pragma", "export", "import",
    "checkpoint", "vacuum", "call", "grant", "revoke", "truncate", "drop", "delete",
    "update", "insert", "alter", "create", "merge", "reset", "begin", "commit",
    "rollback",
)
_RAW_KEYWORD_RE = re.compile(r"\b(" + "|".join(_RAW_FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
_RAW_SET_USE_RE = re.compile(r"^\s*(set|use)\b", re.IGNORECASE)
_RAW_FUNC_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, DANGEROUS_FUNCTIONS), key=len, reverse=True))
    + r"|(?:read|write|http|duckdb|pragma|sqlite|parquet)_\w+|\w+_scan)\s*\(",
    re.IGNORECASE,
)
_RAW_STACKED_RE = re.compile(r";\s*\S")

# A string literal or identifier that looks like a filesystem path or URL.
_PATH_RE = re.compile(
    r"""(
        ^\s*(?:/|~[/\\]|[a-z]:[/\\]|\\\\|\.{1,2}[/\\])     # absolute / home / UNC / relative
      | ^\s*file:                                         # file: URI
      | ://                                               # any URL scheme
      | \.(?:csv|tsv|parquet|json|jsonl|ndjson|sqlite3?|db|duckdb|xlsx?|txt|gz|zst|arrow)\s*$
    )""",
    re.IGNORECASE | re.VERBOSE,
)

_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
_QUOTED_IDENT_RE = re.compile(r'"(?:[^"]|"")*"')
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #


@dataclass
class ValidationResult:
    allowed: bool
    normalized_sql: str | None
    reason: str
    guardrail_type: str
    tables_referenced: list[str] = field(default_factory=list)
    limit_injected: bool = False
    limit_capped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject(guardrail_type: str, reason: str, tables: Iterable[str] = ()) -> ValidationResult:
    return ValidationResult(
        allowed=False,
        normalized_sql=None,
        reason=reason,
        guardrail_type=guardrail_type,
        tables_referenced=sorted(set(tables)),
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _function_names(node: exp.Func) -> set[str]:
    """Every name a function node might be known by, lowercased."""
    names: set[str] = set()
    if isinstance(node, exp.Anonymous):
        names.add(str(node.name).lower())
    else:
        names.add(node.sql_name().lower())
        names.add(type(node).__name__.lower())
        try:
            rendered = node.sql(dialect=DIALECT)
            names.add(rendered.split("(", 1)[0].strip().strip('"').lower())
        except Exception:  # pragma: no cover - rendering is best effort
            pass
    names.discard("")
    names.discard("anonymous")
    return names


def _is_dangerous_function(name: str) -> bool:
    return (
        name in DANGEROUS_FUNCTIONS
        or name.startswith(DANGEROUS_FUNCTION_PREFIXES)
        or name.endswith(DANGEROUS_FUNCTION_SUFFIXES)
    )


def _blank_out(sql: str) -> str:
    """Remove comments, string literals and quoted identifiers for keyword scans."""
    s = _BLOCK_COMMENT_RE.sub(" ", sql)
    s = _STRING_LITERAL_RE.sub("''", s)
    s = _QUOTED_IDENT_RE.sub('""', s)
    s = _LINE_COMMENT_RE.sub(" ", s)
    return s


def _raw_pattern_violation(sql: str) -> str | None:
    """Defense-in-depth text scan; returns a reason string or None."""
    for literal in _STRING_LITERAL_RE.findall(sql):
        value = literal[1:-1].replace("''", "'")
        if _PATH_RE.search(value):
            return f"string literal {literal} looks like a filesystem path or URL"
    stripped = _blank_out(sql)
    if _RAW_STACKED_RE.search(stripped):
        return "text after ';' (stacked statements are not allowed)"
    if m := _RAW_SET_USE_RE.search(stripped):
        return f"statement keyword '{m.group(1).upper()}' is not allowed"
    if m := _RAW_KEYWORD_RE.search(stripped):
        return f"keyword '{m.group(1).upper()}' is not allowed in read-only queries"
    if m := _RAW_FUNC_RE.search(stripped):
        return f"function '{m.group(1)}' is not allowed"
    return None


_STATEMENT_KEYWORDS = frozenset(_RAW_FORBIDDEN_KEYWORDS) | {
    "set", "use", "replace", "describe", "show", "summarize", "explain", "detach", "rollback",
}


def _leading_keyword(sql: str) -> str | None:
    """First word of the statement (ignoring comments), if it is a known non-SELECT keyword."""
    m = re.match(r"\s*([A-Za-z]+)", _BLOCK_COMMENT_RE.sub(" ", _LINE_COMMENT_RE.sub(" ", sql)))
    if m and m.group(1).lower() in _STATEMENT_KEYWORDS:
        return m.group(1).upper()
    return None


def _non_select(sql: str, kind: str) -> ValidationResult:
    return _reject(
        NON_SELECT_STATEMENT,
        f"Only read-only SELECT queries are allowed; {kind} statements are forbidden.",
    )


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}


def _limit_value(limit_node: exp.Expression) -> int | None:
    """Return the integer row count of a LIMIT/FETCH node, or None if unsupported."""
    if isinstance(limit_node, exp.Fetch):
        value = limit_node.args.get("count")
    else:
        value = limit_node.args.get("expression")
    options = limit_node.args.get("limit_options")
    if options is not None and (options.args.get("percent") or options.args.get("with_ties")):
        return None
    if isinstance(value, exp.Literal) and not value.is_string and re.fullmatch(r"\d+", value.this):
        return int(value.this)
    return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def validate_sql(
    sql: str,
    allowed_tables: Iterable[str],
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ValidationResult:
    """Validate model-generated SQL against the read-only policy.

    ``allowed_tables`` is the trusted catalog (e.g. ``DataCatalog.table_names()``).
    """
    catalog = {t.lower() for t in allowed_tables}

    # 1. empty input
    if not isinstance(sql, str) or not sql.strip():
        return _reject(EMPTY_QUERY, "Query is empty.")

    # 2. statement count (sqlglot.parse yields None for empty trailing statements)
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except (ParseError, TokenError) as exc:
        if keyword := _leading_keyword(sql):
            return _non_select(sql, keyword)
        return _reject(MALFORMED_SQL, f"SQL could not be parsed: {exc}")
    if len(statements) > 1:
        return _reject(
            MULTIPLE_STATEMENTS,
            f"Exactly one statement is allowed; found {len(statements)}.",
        )

    # 3. parse the single statement
    try:
        tree = sqlglot.parse_one(sql, dialect=DIALECT)
    except (ParseError, TokenError) as exc:
        return _reject(MALFORMED_SQL, f"SQL could not be parsed: {exc}")
    if tree is None:
        return _reject(EMPTY_QUERY, "Query is empty.")

    # 4. root must be a read-only query
    if isinstance(tree, exp.Block):
        return _reject(MULTIPLE_STATEMENTS, "Exactly one statement is allowed.")
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        if isinstance(tree, exp.Command):
            kind = str(tree.this).upper()
        else:
            kind = _leading_keyword(sql) or (sql.strip().split(None, 1)[0].upper())
        return _non_select(sql, kind)

    # 5. forbidden nodes anywhere (data-modifying CTEs, SELECT INTO, ...)
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            return _reject(
                FORBIDDEN_OPERATION,
                f"Forbidden operation '{type(node).__name__.upper()}' found inside the query.",
            )

    # 6. dangerous functions
    for func in tree.find_all(exp.Func):
        for name in _function_names(func):
            if _is_dangerous_function(name):
                return _reject(
                    DANGEROUS_FUNCTION,
                    f"Function '{name}' is not allowed (file, network, system or extension access).",
                )

    # 7. filesystem paths in string literals
    for lit in tree.find_all(exp.Literal):
        if lit.is_string and _PATH_RE.search(lit.this):
            return _reject(
                FILESYSTEM_PATH,
                f"String literal '{lit.this}' looks like a filesystem path or URL; "
                "querying files directly is not allowed.",
            )

    # 8. table references must be in the trusted catalog
    cte_names = _cte_names(tree)
    referenced: set[str] = set()
    for table in tree.find_all(exp.Table):
        target = table.this
        if not isinstance(target, exp.Identifier):
            # Table-valued function (e.g. range()); already vetted in step 6.
            continue
        name = target.name
        lname = name.lower()
        if _PATH_RE.search(name) or "/" in name or "\\" in name:
            return _reject(
                FILESYSTEM_PATH,
                f"'{name}' looks like a file path; only mounted tables can be queried.",
                referenced,
            )
        db = (table.args.get("db") and table.db) or ""
        catalog_part = (table.args.get("catalog") and table.catalog) or ""
        if catalog_part or (db and db.lower() != "main"):
            qualified = ".".join(p for p in (catalog_part, db, name) if p)
            return _reject(
                UNKNOWN_TABLE,
                f"Table '{qualified}' is not allowed; reference mounted tables by plain name only.",
                referenced,
            )
        if not db and lname in cte_names:
            continue
        if lname not in catalog:
            return _reject(
                UNKNOWN_TABLE,
                f"Unknown table '{name}'. Available tables: {', '.join(sorted(catalog)) or '(none)'}.",
                referenced,
            )
        referenced.add(lname)

    # 9. raw-text defense in depth
    if violation := _raw_pattern_violation(sql):
        return _reject(SUSPICIOUS_PATTERN, f"Suspicious SQL pattern: {violation}.", referenced)

    # 10. LIMIT enforcement on the outermost query
    limit_injected = limit_capped = False
    limit_node = tree.args.get("limit")
    if limit_node is None:
        tree.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        limit_injected = True
        reason = f"Approved. No LIMIT found; injected LIMIT {max_rows}."
    else:
        value = _limit_value(limit_node)
        if value is None:
            return _reject(
                INVALID_LIMIT,
                "LIMIT must be a plain non-negative integer literal (no expressions, PERCENT or WITH TIES).",
                referenced,
            )
        if value > max_rows:
            limit_node.replace(exp.Limit(expression=exp.Literal.number(max_rows)))
            # A FETCH node lives in the same 'limit' slot; replace() keeps OFFSET intact.
            limit_capped = True
            reason = f"Approved. LIMIT {value} exceeds the maximum; capped to LIMIT {max_rows}."
        else:
            reason = f"Approved. Existing LIMIT {value} preserved."

    return ValidationResult(
        allowed=True,
        normalized_sql=tree.sql(dialect=DIALECT),
        reason=reason,
        guardrail_type=PASSED,
        tables_referenced=sorted(referenced),
        limit_injected=limit_injected,
        limit_capped=limit_capped,
    )
