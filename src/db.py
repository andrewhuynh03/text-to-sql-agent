"""Dynamic DuckDB catalog over local data files.

``DataCatalog`` opens an in-memory DuckDB connection, recursively discovers
supported files under a path, and mounts each one as a read-only view with a
deterministic, sanitized SQL identifier. Nothing about any particular dataset
(table names, columns, joins) is hardcoded here.

Supported inputs: ``.csv``, ``.parquet``, ``.json`` and ``.sqlite`` files, or a
directory containing any mix of them.

Security model
--------------
* Mounting is *trusted application setup*: only this module builds file-reading
  SQL, and only from paths it discovered itself, never from model output.
* After mounting, the connection is sandboxed: external access is restricted to
  exactly the mounted files, extension auto-install/auto-load is disabled, and
  the configuration is locked so later SQL cannot undo it. This is a second
  layer underneath the sqlglot guardrails, not a replacement for them.
* Callers get table names, schemas and sample rows, never filesystem paths.
"""

from __future__ import annotations

import datetime as _dt
import decimal
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".json": "json",
    ".sqlite": "sqlite",
}

SAMPLE_ROWS = 3
DEFAULT_MAX_FETCH_ROWS = 1000


class UnknownTableError(KeyError):
    """Raised when a caller asks for a table that is not in the mounted catalog."""

    def __str__(self) -> str:  # KeyError's default str() adds quotes
        return str(self.args[0]) if self.args else "unknown table"


@dataclass(frozen=True)
class MountedTable:
    """A view registered in the catalog. ``source_path`` is internal only."""

    name: str
    source_format: str
    source_path: Path = field(repr=False)
    source_object: str | None = None  # table name inside a SQLite file


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    elapsed_ms: float


# --------------------------------------------------------------------------- #
# Identifier helpers
# --------------------------------------------------------------------------- #


def quote_identifier(name: str) -> str:
    """Quote a SQL identifier for DuckDB, escaping embedded double quotes."""
    return '"' + name.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    """Quote a SQL string literal, escaping embedded single quotes."""
    return "'" + value.replace("'", "''") + "'"


def sanitize_identifier(raw: str) -> str:
    """Turn an arbitrary file/table name into a lowercase SQL identifier.

    * lowercases
    * replaces every non-alphanumeric character with ``_``
    * collapses repeated underscores and trims them from the ends
    * prefixes ``t_`` when the result starts with a digit
    * falls back to ``table`` for empty results
    """
    ident = re.sub(r"[^a-z0-9]", "_", raw.lower())
    ident = re.sub(r"_+", "_", ident).strip("_")
    if not ident:
        ident = "table"
    if ident[0].isdigit():
        ident = f"t_{ident}"
    return ident


def to_jsonable(value: Any) -> Any:
    """Convert DuckDB result values into JSON-serializable Python values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else str(value)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, _dt.timedelta):
        return str(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    return str(value)


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #


class DataCatalog:
    """In-memory DuckDB catalog with one view per discovered data source."""

    def __init__(self, data_path: str | Path, *, sandbox: bool = True) -> None:
        self.data_path = Path(data_path).expanduser().resolve()
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")

        self.con = duckdb.connect(":memory:")
        self._tables: dict[str, MountedTable] = {}
        self._reserved = self._load_reserved_keywords()
        self.warnings: list[str] = []

        for path in self._discover_files(self.data_path):
            self._mount_file(path)

        if not self._tables:
            raise ValueError(
                f"No supported data files ({', '.join(SUPPORTED_EXTENSIONS)}) found under {data_path}"
            )
        if sandbox:
            self._apply_sandbox()

    # ------------------------------------------------------------------ setup

    def _load_reserved_keywords(self) -> set[str]:
        rows = self.con.execute(
            "SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category = 'reserved'"
        ).fetchall()
        return {r[0].lower() for r in rows}

    @staticmethod
    def _discover_files(root: Path) -> list[Path]:
        if root.is_file():
            if root.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file type '{root.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
                )
            return [root]
        found = []
        for path in root.rglob("*"):
            rel_parts = path.relative_to(root).parts
            # Skip hidden files/dirs such as .git or .venv.
            if any(part.startswith(".") for part in rel_parts):
                continue
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(path)
        # Deterministic order => deterministic collision suffixes.
        return sorted(found, key=lambda p: p.relative_to(root).as_posix().lower())

    def _unique_name(self, raw: str) -> str:
        base = sanitize_identifier(raw)
        if base in self._reserved:
            base = f"{base}_tbl"
        name, n = base, 2
        while name in self._tables:
            name, n = f"{base}_{n}", n + 1
        return name

    def _mount_file(self, path: Path) -> None:
        fmt = SUPPORTED_EXTENSIONS[path.suffix.lower()]
        if fmt == "sqlite":
            self._mount_sqlite(path)
            return

        name = self._unique_name(path.stem)
        reader = {
            "csv": self.con.read_csv,
            "parquet": self.con.read_parquet,
            "json": self.con.read_json,
        }[fmt]
        try:
            relation = reader(str(path))
            relation.create_view(name, replace=True)
        except duckdb.Error as exc:
            self.warnings.append(f"Skipped {path.name}: {exc}")
            return
        self._tables[name] = MountedTable(name=name, source_format=fmt, source_path=path)

    def _sqlite_tables(self, path: Path) -> list[str]:
        uri = path.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
                "ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def _ensure_sqlite_extension(self) -> bool:
        try:
            self.con.execute("LOAD sqlite")
            return True
        except duckdb.Error:
            pass
        try:
            self.con.execute("INSTALL sqlite")
            self.con.execute("LOAD sqlite")
            return True
        except duckdb.Error as exc:
            self.warnings.append(f"DuckDB sqlite extension unavailable ({exc}); copying via sqlite3")
            return False

    def _mount_sqlite(self, path: Path) -> None:
        """Mount every user table/view of a SQLite file as a DuckDB view.

        This is trusted setup code: the file path and table names come from our
        own discovery, and are quoted as literals/identifiers before use.
        """
        try:
            tables = self._sqlite_tables(path)
        except sqlite3.Error as exc:
            self.warnings.append(f"Skipped {path.name}: {exc}")
            return

        use_extension = self._ensure_sqlite_extension()
        for table in tables:
            name = self._unique_name(table)
            try:
                if use_extension:
                    self.con.execute(
                        f"CREATE OR REPLACE VIEW {quote_identifier(name)} AS "
                        f"SELECT * FROM sqlite_scan({quote_literal(str(path))}, {quote_literal(table)})"
                    )
                else:
                    self._copy_sqlite_table(path, table, name)
            except (duckdb.Error, sqlite3.Error) as exc:
                self.warnings.append(f"Skipped {path.name}:{table}: {exc}")
                continue
            self._tables[name] = MountedTable(
                name=name, source_format="sqlite", source_path=path, source_object=table
            )

    def _copy_sqlite_table(self, path: Path, table: str, name: str) -> None:
        """Fallback when the sqlite extension cannot be loaded (e.g. offline)."""
        self.con.execute("CREATE SCHEMA IF NOT EXISTS _mounted")
        uri = path.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            cur = conn.execute(f"SELECT * FROM {quote_identifier(table)}")
            cols = [d[0] for d in cur.description]
            info = conn.execute(f"PRAGMA table_info({quote_identifier(table)})").fetchall()
            declared = {row[1]: (row[2] or "").upper() for row in info}

            def duck_type(col: str) -> str:
                t = declared.get(col, "")
                if "INT" in t:
                    return "BIGINT"
                if any(k in t for k in ("REAL", "FLOA", "DOUB", "NUMERIC", "DECIMAL")):
                    return "DOUBLE"
                if "BLOB" in t:
                    return "BLOB"
                return "VARCHAR"

            target = f"_mounted.{quote_identifier(name)}"
            col_defs = ", ".join(f"{quote_identifier(c)} {duck_type(c)}" for c in cols)
            self.con.execute(f"CREATE OR REPLACE TABLE {target} ({col_defs})")
            placeholders = ", ".join("?" for _ in cols)
            rows = cur.fetchall()
            if rows:
                self.con.executemany(f"INSERT INTO {target} VALUES ({placeholders})", rows)
        self.con.execute(f"CREATE OR REPLACE VIEW {quote_identifier(name)} AS SELECT * FROM {target}")

    def _apply_sandbox(self) -> None:
        """Restrict the engine to the mounted files and lock configuration."""
        allowed = sorted({str(t.source_path) for t in self._tables.values()})
        self.con.execute(f"SET allowed_paths = [{', '.join(quote_literal(p) for p in allowed)}]")
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET autoinstall_known_extensions = false")
        self.con.execute("SET autoload_known_extensions = false")
        self.con.execute("SET lock_configuration = true")

    # ---------------------------------------------------------------- public

    def table_names(self) -> list[str]:
        """Sorted list of mounted view names (the trusted catalog)."""
        return sorted(self._tables)

    def has_table(self, name: str) -> bool:
        return name.lower() in self._tables

    def _resolve(self, table_name: str) -> MountedTable:
        key = str(table_name).strip().strip('"').lower()
        if key not in self._tables:
            raise UnknownTableError(
                f"Unknown table '{table_name}'. Available tables: {', '.join(self.table_names())}"
            )
        return self._tables[key]

    def list_tables(self) -> list[dict[str, Any]]:
        """Return name, source format, column count and row count per table."""
        out = []
        for name in self.table_names():
            table = self._tables[name]
            q = quote_identifier(name)
            n_cols = len(self.con.execute(f"DESCRIBE {q}").fetchall())
            n_rows = self.con.execute(f"SELECT count(*) FROM {q}").fetchone()[0]
            out.append(
                {
                    "table": name,
                    "source_format": table.source_format,
                    "column_count": n_cols,
                    "row_count": int(n_rows),
                }
            )
        return out

    def get_table_schema(self, table_name: str) -> dict[str, Any]:
        """Return column names, types, nullability and up to three sample rows."""
        table = self._resolve(table_name)
        q = quote_identifier(table.name)
        describe = self.con.execute(f"DESCRIBE {q}").fetchall()
        columns = [
            {"name": row[0], "type": row[1], "nullable": (row[2] or "").upper() != "NO"}
            for row in describe
        ]
        cur = self.con.execute(f"SELECT * FROM {q} LIMIT {SAMPLE_ROWS}")
        col_names = [d[0] for d in cur.description]
        sample_rows = [
            {c: to_jsonable(v) for c, v in zip(col_names, row)} for row in cur.fetchall()
        ]
        return {
            "table": table.name,
            "source_format": table.source_format,
            "columns": columns,
            "sample_rows": sample_rows,
        }

    def execute_query(self, sql: str, max_rows: int = DEFAULT_MAX_FETCH_ROWS) -> QueryResult:
        """Execute SQL and fetch at most ``max_rows`` rows.

        This method does NOT validate SQL. It must only be called with SQL that
        has already been approved by ``src.guardrails``.
        """
        start = time.perf_counter()
        cur = self.con.execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        fetched = cur.fetchmany(max_rows + 1)
        elapsed_ms = (time.perf_counter() - start) * 1000
        truncated = len(fetched) > max_rows
        rows = [[to_jsonable(v) for v in row] for row in fetched[:max_rows]]
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            elapsed_ms=round(elapsed_ms, 2),
        )

    def fingerprint(self) -> dict[str, Any]:
        """Integrity snapshot: mounted tables, row counts and source-file hashes.

        Used by the evaluator to prove adversarial prompts changed nothing.
        Internal only; never exposed to the model.
        """
        import hashlib

        tables = {t["table"]: t["row_count"] for t in self.list_tables()}
        hashes = {}
        for path in sorted({t.source_path for t in self._tables.values()}):
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            hashes[path.name] = digest.hexdigest()
        return {"tables": tables, "source_sha256": hashes}

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "DataCatalog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
