"""Text-to-SQL Data Analyst Agent - command-line entry point.

Milestone 1: mounts the data path and prints the discovered catalog.
The interactive agent loop is added in a later milestone.
"""

from __future__ import annotations

import argparse
import sys

from src.db import DataCatalog

DEFAULT_DATA_PATH = "data/sample/"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text-to-SQL data analyst agent")
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_PATH,
        help="Directory, or a single .csv/.parquet/.json/.sqlite file (default: data/sample/)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        catalog = DataCatalog(args.data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    with catalog:
        for warning in catalog.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        tables = catalog.list_tables()
        print(f"Mounted {len(tables)} tables from {args.data}:")
        for t in tables:
            print(
                f"  {t['table']:<24} {t['source_format']:<8} "
                f"{t['column_count']:>3} cols {t['row_count']:>8,} rows"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
