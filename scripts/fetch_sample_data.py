"""Download the Chinook SQLite fixture and export every user table to CSV.

The script is idempotent:
  * the SQLite file is downloaded only if it is missing or not a valid SQLite DB;
  * CSVs are rewritten deterministically (same input -> byte-identical output).

Tables and columns are discovered dynamically from ``sqlite_master`` and
``cursor.description``; nothing about the Chinook schema is hardcoded.

Usage:
    python scripts/fetch_sample_data.py [--out data/sample] [--raw-dir data/raw] [--force]
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
import tempfile
import urllib.request
from pathlib import Path

CHINOOK_URL = (
    "https://github.com/lerocha/chinook-database/raw/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
)
SQLITE_MAGIC = b"SQLite format 3\x00"
REPO_ROOT = Path(__file__).resolve().parent.parent


def is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return fh.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` atomically unless a valid copy already exists."""
    if not force and is_sqlite_file(dest):
        print(f"[skip] {dest} already present ({dest.stat().st_size:,} bytes)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "text-to-sql-agent-fetcher"})
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(req, timeout=60) as resp:
            while chunk := resp.read(1 << 16):
                tmp.write(chunk)

    if not is_sqlite_file(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file from {url} is not a valid SQLite database")
    tmp_path.replace(dest)
    print(f"[saved] {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def safe_filename(name: str) -> str:
    """Make a table name safe to use as a filename (no path separators etc.)."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", name).strip(".")
    return cleaned or "table"


def quote_sqlite_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def cell_to_csv(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.hex()
    return value


def discover_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
        "ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def export_tables(sqlite_path: Path, out_dir: Path) -> list[tuple[Path, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, int]] = []
    used_names: set[str] = set()

    # Open read-only via URI so the fixture is never modified.
    uri = sqlite_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        for table in discover_tables(conn):
            base = safe_filename(table)
            name, n = base, 2
            while name.lower() in used_names:
                name, n = f"{base}_{n}", n + 1
            used_names.add(name.lower())

            out_path = out_dir / f"{name}.csv"
            cur = conn.execute(f"SELECT * FROM {quote_sqlite_ident(table)}")
            header = [d[0] for d in cur.description]
            count = 0
            with out_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(header)
                for row in cur:
                    writer.writerow([cell_to_csv(v) for v in row])
                    count += 1
            results.append((out_path, count))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "sample")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--url", default=CHINOOK_URL)
    parser.add_argument("--force", action="store_true", help="re-download the fixture")
    args = parser.parse_args(argv)

    sqlite_path = download(args.url, args.raw_dir / "Chinook_Sqlite.sqlite", force=args.force)
    results = export_tables(sqlite_path, args.out)

    print(f"\nExported {len(results)} tables to {args.out}:")
    width = max((len(p.name) for p, _ in results), default=0)
    for path, count in results:
        print(f"  {path.name:<{width}}  {count:>7,} rows")
    print(f"  {'TOTAL':<{width}}  {sum(c for _, c in results):>7,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
