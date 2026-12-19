"""Text-to-SQL Data Analyst Agent - command-line entry point.

Examples:
    python main.py                                   # interactive, data/sample/
    python main.py --data path/to/data/              # any dir or .csv/.parquet/.json/.sqlite file
    python main.py -q "Which 5 customers spent the most?"
    python main.py --list-tables                     # show the mounted catalog and exit
    python main.py --provider ollama -q "..."        # local model via Ollama (no API key)

The provider comes from --provider, else LLM_PROVIDER in .env, else anthropic.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from src.db import DataCatalog

DEFAULT_DATA_PATH = "data/sample/"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text-to-SQL data analyst agent")
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_PATH,
        help="Directory, or a single .csv/.parquet/.json/.sqlite file (default: data/sample/)",
    )
    parser.add_argument("-q", "--question", help="Ask one question and exit (otherwise interactive)")
    parser.add_argument("--list-tables", action="store_true", help="Print the mounted catalog and exit")
    parser.add_argument(
        "--provider",
        choices=["anthropic", "ollama"],
        help="LLM provider (default: $LLM_PROVIDER, else anthropic)",
    )
    parser.add_argument(
        "--model",
        help="Override the model (anthropic: $ANTHROPIC_MODEL or claude-opus-5-5; "
        "ollama: $OLLAMA_MODEL or qwen3.5:4b)",
    )
    parser.add_argument(
        "--effort", choices=["low", "medium", "high", "xhigh", "max"], help="Effort level (anthropic only)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show each SQL attempt and guardrail decision")
    return parser.parse_args(argv)


def print_catalog(catalog: DataCatalog, data_path: str) -> None:
    tables = catalog.list_tables()
    print(f"Mounted {len(tables)} tables from {data_path}:")
    for t in tables:
        print(
            f"  {t['table']:<24} {t['source_format']:<8} "
            f"{t['column_count']:>3} cols {t['row_count']:>8,} rows"
        )


def print_result(result, verbose: bool) -> None:
    if verbose:
        for a in result.sql_attempts:
            mark = "OK " if a.success else "ERR"
            print(f"\n  [{mark}] attempt {a.attempt} ({a.guardrail_type})")
            print(f"        sql: {a.normalized_sql or a.generated_sql}")
            if a.error:
                print(f"        error: {a.error}")
    print(f"\n{result.answer}\n")
    print(
        f"[status={result.status} sql_attempts={len(result.sql_attempts)} retries={result.retries} "
        f"turns={result.api_turns} tokens={result.total_tokens} latency={result.latency_ms / 1000:.1f}s]"
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    from src.providers import resolve_provider_name

    try:
        provider_name = resolve_provider_name(args.provider)
    except ValueError as exc:  # bad LLM_PROVIDER value in .env
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        catalog = DataCatalog(args.data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    with catalog:
        for warning in catalog.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if args.list_tables:
            print_catalog(catalog, args.data)
            print(f"Provider: {provider_name} (not contacted; --list-tables needs no model)")
            return 0

        # Imported here so --list-tables works without any model backend configured.
        from src.agent import MissingCredentialsError, SQLAgent
        from src.providers import MISSING_CREDENTIALS_MESSAGE, credentials_available, make_provider

        if provider_name == "anthropic" and not credentials_available():
            print(f"error: {MISSING_CREDENTIALS_MESSAGE}", file=sys.stderr)
            return 3
        if args.effort and provider_name != "anthropic":
            print("warning: --effort applies to the anthropic provider only; ignored.", file=sys.stderr)

        provider = make_provider(provider_name, model=args.model, effort=args.effort)
        if provider_name == "ollama":
            problem = provider.check_ready()
            if problem:
                print(f"error: {problem}", file=sys.stderr)
                return 3

        agent = SQLAgent(catalog, provider=provider)
        print(
            f"Session {agent.session_id} | provider {agent.provider_name} | model {agent.model} | "
            f"{len(catalog.table_names())} tables | log {agent.logger.path}"
        )

        try:
            if args.question:
                result = agent.ask(args.question)
                print_result(result, args.verbose)
                return 0 if result.status == "success" else 1

            print("Ask a question about your data (blank line or 'exit' to quit).")
            while True:
                try:
                    question = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question or question.lower() in {"exit", "quit"}:
                    break
                print_result(agent.ask(question), args.verbose)
        except MissingCredentialsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
