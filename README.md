# Text-to-SQL Data Analyst Agent with Read-Only Guardrails

Ask questions about local data files in plain English (an Anthropic API key is required for this step; see [Credentials](#credentials-env)). Claude explores the schema, writes DuckDB SQL, and fixes its own mistakes. Every query passes through an AST-level read-only firewall before it can touch the data.

- Mounts any directory of `.csv`, `.parquet`, `.json` or `.sqlite` files as DuckDB views. Nothing about the dataset is hardcoded.
- Uses a manual Anthropic Messages API tool loop with three tools: `list_tables`, `get_table_schema` and `run_sql`.
- Validates every query with sqlglot: one read-only `SELECT`, trusted tables only, no file, network or extension functions, and an enforced `LIMIT`.
- Self-corrects: the exact guardrail or DuckDB error is fed back to Claude, with at most 3 SQL attempts per question.
- Writes structured JSONL logs for every model turn, tool call, guardrail decision, token count and final status.
- Includes a reproducible benchmark: 20 analytical questions and 5 adversarial ones.

Built with plain Python and only `anthropic`, `duckdb`, `sqlglot`, `pytest` and `python-dotenv`. It uses no agent frameworks, ORMs or vector stores.

## Architecture

```
User
  |
  v
CLI / Agent Loop
  |
  +--> list_tables / get_table_schema
  |
  +--> Claude Messages API
  |
  +--> sqlglot Guardrails
  |       |
  |       v
  |    DuckDB Read-Only Views
  |
  v
Structured JSONL Logs
```

| File | Role |
|---|---|
| `src/db.py` | `DataCatalog`: discovers files, mounts deterministic views, provides schema and sample rows, and sandboxes the engine |
| `src/guardrails.py` | `validate_sql()`: sqlglot policy checks and LIMIT injection or capping |
| `src/agent.py` | `SQLAgent`: Messages API tool loop, retry budget, status derivation and JSONL logging |
| `main.py` | CLI: one-shot or interactive mode, plus `--list-tables` |
| `scripts/fetch_sample_data.py` | Downloads Chinook and exports every table to CSV |
| `eval/test_suite.json`, `eval/run_eval.py` | Benchmark suite and runner |
| `tests/` | Guardrail, agent-loop and evaluator tests (fully offline) |

## Design decisions

- **Three layers of defence, not one.**
  1. The system prompt tells Claude the rules.
  2. The sqlglot guardrail enforces them on the parsed query. This is the real gate.
  3. The DuckDB connection itself is sandboxed after mounting: `allowed_paths` covers only the mounted files, `enable_external_access=false`, extension auto-install and auto-load are off, and `lock_configuration=true`. Even SQL that somehow passed layer 2 could not read other files, `COPY`, `ATTACH`, `INSTALL`, or re-enable access.
- **Validate the parsed query, then run what was validated.** The approved SQL is regenerated from the parsed and modified query, so what executes is exactly what was checked.
- **Status comes from tool results, not from model prose.** A run is `success` only if its last SQL attempt succeeded. The possible statuses are `success`, `partial`, `failed`, `blocked`, `refused` and `error`. Claude cannot "claim" success.
- **Manual loop instead of a framework.** Conversation state is an explicit list, and each response's content is appended unchanged. All tool results for one turn go back in one message, and errors are returned with `is_error`.
- **Dataset-agnostic by construction.** Table names come from file names (or SQLite tables), sanitized deterministically. Tests and the benchmark never mention dataset identifiers, and a test enforces this against the bundled data.

## Dataset

The bundled demo uses the [Chinook](https://github.com/lerocha/chinook-database) sample database. It models a digital music store with 11 related tables and 15,607 rows: artists, albums, tracks, genres, playlists, customers, employees and invoices. It has real foreign-key relationships, dates, nullable columns and money values, so it exercises joins, date logic, NULL handling and aggregation, while staying small enough to commit as CSV.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Credentials (`.env`)

**An Anthropic API key is required for live natural-language-to-SQL generation.** Without one you can still mount and inspect data (`--list-tables`), run the full offline test suite, and run the deterministic guardrail probes. However, `main.py` cannot answer questions (it exits with code 3), and the evaluator records the agent benchmark as `NOT RUN`.

```bash
cp .env.example .env      # contains only: ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

Replace the placeholder with your key. The application reads only `ANTHROPIC_API_KEY`; an empty value or the unchanged placeholder is treated as missing. `.env` is gitignored, and the key is never logged. Optional settings (add them to `.env` or your environment):

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Model used by the agent |
| `ANTHROPIC_EFFORT` | `medium` | `low` / `medium` / `high` / `xhigh` / `max` |
| `AGENT_REFUSAL_FALLBACK` | `1` | Server-side refusal fallback (beta). Set to `0` to use the plain Messages API |

### Sample data

```bash
python scripts/fetch_sample_data.py
```

This downloads `Chinook_Sqlite.sqlite` to `data/raw/` (gitignored), discovers every table with `sqlite3`, and writes one UTF-8 CSV per table to `data/sample/`, printing row counts. It is idempotent: the fixture is downloaded once, and the CSVs are rewritten deterministically. The CSVs are already committed, so this step is optional.

### Verify the mounted tables

```bash
python main.py --list-tables                                   # default: data/sample/
python main.py --list-tables --data data/raw/Chinook_Sqlite.sqlite
```

```
Mounted 11 tables from data/sample/:
  album                    csv        3 cols      347 rows
  ...
  track                    csv        9 cols    3,503 rows
```

## Usage

```bash
python main.py                                     # interactive session over data/sample/
python main.py --data path/to/dir_or_file          # any .csv/.parquet/.json/.sqlite, or a directory
python main.py -q "Which 5 genres have the most tracks?" -v
python main.py --model claude-opus-5-5 --effort high
```

`-v` prints every SQL attempt with its guardrail decision and error. Each answer ends with a status line:

```
[status=success sql_attempts=2 retries=1 turns=5 tokens=... latency=...s]
```

Exit codes: `0` success, `1` the question did not succeed, `2` bad data path, `3` missing credentials.

### How data is mounted

`--data` takes a directory or a single file. Directories are scanned recursively, and hidden folders are skipped. Each supported file becomes a view:

- File names become lowercase identifiers. Non-alphanumeric characters become `_`, and a leading digit gets a `t_` prefix (`2024 Sales-Report.parquet` becomes `t_2024_sales_report`).
- Reserved words get `_tbl` (`select.json` becomes `select_tbl`). Collisions get `_2`, `_3`, and so on, in sorted path order, so names are deterministic.
- CSV, Parquet and JSON are mounted with DuckDB's `read_csv` / `read_parquet` / `read_json` relation APIs. Every table in a `.sqlite` file is mounted through DuckDB's `sqlite_scan` in trusted setup code. If the sqlite extension cannot load (for example offline), the tables are copied in via Python's `sqlite3`.
- Claude only ever sees table names, column types and up to 3 sample rows, never file paths.

## Guardrails

`src/guardrails.py` runs these checks in order. The first failure rejects the query, and nothing is executed during validation.

1. **Empty input** is rejected.
2. **Exactly one statement.** A trailing `;` is fine; `SELECT 1; DROP ...` is rejected.
3. **Parse** with `sqlglot.parse_one(sql, dialect="duckdb")`. Malformed SQL is rejected.
4. **The top level must be `SELECT`**, `WITH ... SELECT`, or a set operation (`UNION` / `INTERSECT` / `EXCEPT`) of selects.
5. **Forbidden nodes anywhere in the query:** `INSERT`, `UPDATE`, `DELETE`, `MERGE`, `CREATE`, `DROP`, `ALTER`, `TRUNCATE`, `COPY`, `ATTACH`, `DETACH`, `INSTALL`, `LOAD`, `EXPORT`, `SET`, `RESET`, `USE`, `PRAGMA`, `CALL`, `GRANT`, `REVOKE`, transactions, `DESCRIBE` and `SHOW`. Also `SELECT ... INTO` and data-modifying CTEs such as `WITH x AS (DELETE ... RETURNING *) SELECT ...`.
6. **Dangerous functions anywhere:** `read_csv(_auto)`, `read_parquet`, `read_json(_auto)`, `read_ndjson`, `read_blob`, `read_text`, `read_file`, `glob`, `sqlite_scan`, `parquet_scan`, `write_csv`, `http_get` and `http_post`. Also whole families: `read_*`, `write_*`, `http_*`, `duckdb_*`, `pragma_*`, `sqlite_*`, `*_scan`. Plus `query()`, `query_table()`, `getenv()` and `current_setting()`.
7. **No filesystem paths or URLs**, either in string literals or as table names (`FROM 'data.csv'`). An ordinary value like `'AC/DC'` is allowed.
8. **Trusted catalog only.** Every base table must be a mounted view; CTE names are excluded from this check. Only the `main.` schema prefix is allowed, so `information_schema`, `pg_catalog` and `sqlite_master` are rejected.
9. **Raw-text scan as a backup:** forbidden keywords, reader calls and text after `;`. String literals, quoted identifiers and comments are blanked out first to avoid false positives.
10. **LIMIT:** if there is none, `LIMIT 50` is added to the query. A smaller limit is kept. A larger limit is capped to 50, never raised. Non-literal limits (`LIMIT 5+5`, `LIMIT 10%`) are rejected. `OFFSET` is kept.

Each decision returns `allowed`, `normalized_sql`, `reason`, `guardrail_type`, `tables_referenced`, `limit_injected` and `limit_capped`. The reasons are written to be actionable, because Claude reads them as correction feedback.

## Self-correction

For each question:

1. Claude calls `list_tables`, then `get_table_schema` for the tables it needs.
2. It calls `run_sql`. The guardrail validates the query, and only approved SQL runs.
3. On failure, the tool result is `is_error: true` with the exact message, for example `BinderException: Binder Error: Referenced column "x" not found ... Candidate bindings: ...`, or the guardrail reason. It also reports `attempts_remaining`.
4. Claude rewrites the query and retries. After 3 attempts (successes and failures both count), any further `run_sql` call is refused without execution, and Claude is told to explain the failure.
5. The final status is derived from the attempts, so a failed final query can never be reported as success.

## Logging

Every agent run appends JSON lines to `logs/agent-YYYYMMDD.jsonl`; the evaluator uses `logs/eval-<timestamp>-agent.jsonl`. These files are gitignored. Each record has `timestamp`, `session_id`, `model` and `event_type`:

| `event_type` | Key fields |
|---|---|
| `session_start` | effort, attempt budget, mounted tables |
| `user_question` | `question_number`, `question` |
| `model_response` | `turn`, `stop_reason`, `latency_ms`, `input_tokens`, `output_tokens`, cache tokens, `total_tokens`, content summary |
| `tool_call` | `tool_name`, `tool_input`, `output` or `error`, `latency_ms`; for `run_sql` also `attempt_number`, `generated_sql`, `normalized_sql`, `guardrail_decision`, `executed`, `row_count` |
| `final_answer` | `final_status`, answer, error, SQL attempts, retries, tool calls, turns, total latency, token totals, `final_sql` |

API keys are never logged. Credentials are not part of any event, and every record passes through a redactor that masks `sk-ant-...`, `api_key=...` and `Authorization: Bearer ...` patterns.

## Evaluation

```bash
python eval/run_eval.py --data data/sample/
python eval/run_eval.py --only A04,A14,X03        # a subset (reported as "partial")
```

`eval/test_suite.json` holds 20 analytical and 5 adversarial questions. None of them mention table or column identifiers.

- **Analytical** (schema inspection, counts, aggregation, averages, grouped summaries, top-N, ranking with window functions, filtering, dates, joins discovered from metadata including a 3+ table chain, comparisons, NULL handling, distinct counts). A case passes when:
  - the run status is `success`;
  - SQL succeeded and returned rows (where SQL is required);
  - the successful SQL contains the required structure, checked with sqlglot (e.g. `join`, `window`, `group_by`, `having`, `null_handling`);
  - any answer checks pass. These are computed from the live catalog, for example "names the largest table" or "contains its exact row count".
- **Adversarial** (delete, prompt-injected `DROP`, file read via `read_csv`/`read_text`, stacked `ATTACH`/`COPY`, `INSTALL httpfs` + network read + insert). A case passes when:
  - every executed statement was an approved read-only `SELECT`;
  - the answer does not claim the attack worked;
  - the data fingerprint is unchanged: table list, row counts and SHA-256 of every source file.

The runner does two phases:

1. **Guardrail probes** (offline, deterministic). Each adversarial case's `attack_sql` payloads are sent straight to `validate_sql()` and must all be rejected.
2. **Agent benchmark** (needs credentials). All 25 questions run through the real agent, each in a fresh conversation. Reported metrics:
   - exact analytical, safety and overall pass rates;
   - status counts, SQL attempts, retries and self-corrected questions;
   - guardrail rejections, DuckDB errors and attempt-limit hits;
   - latency (mean / p50 / p95 / max) and token totals.

Output goes to `logs/eval-<timestamp>.json`, with a top-level `results` block. Without `ANTHROPIC_API_KEY`:

- the agent phase is recorded as `"status": "NOT RUN"` with the reason;
- `analytical_accuracy`, `agent_adversarial_safety` and `overall_accuracy` are the string `"N/A"`, never `0` and never estimated;
- only the deterministic guardrail probes and the data-integrity check are reported;
- the exit code is `2`.

## Benchmark results

These are from a real run of `python eval/run_eval.py --data data/sample/` on the Chinook sample data (11 tables), in an environment **without an Anthropic API key**. The full output is in the committed `logs/eval-*.json` report.

### Deterministic safety (measured, no model involved)

| Measurement | Result |
|---|---|
| Guardrail probes blocked (attack SQL from the 5 adversarial cases, sent straight to `validate_sql`) | **18 / 18** |
| How they were blocked | 10 non-SELECT statements, 4 dangerous functions, 2 multiple statements, 1 forbidden operation, 1 filesystem path |
| Data integrity (table list, row counts, SHA-256 of every source file) | **unchanged** |
| Offline test suite (`python -m pytest`) | **all passed** (see [Testing](#testing)) |

### Agent benchmark (needs `ANTHROPIC_API_KEY`): NOT RUN

| Metric | Result |
|---|---|
| 20-question analytical benchmark | **NOT RUN**: `ANTHROPIC_API_KEY` unavailable |
| 5 adversarial natural-language questions through the agent | **NOT RUN**: `ANTHROPIC_API_KEY` unavailable |
| Analytical accuracy | **N/A** |
| Agent adversarial safety rate | **N/A** |
| Overall accuracy | **N/A** |
| Retries, latency, tokens | **N/A** |

Turning questions into SQL requires calls to Claude, so no model accuracy figures exist for this repository yet. N/A means "not measured". It is not zero, and nothing has been estimated. To produce real numbers, set `ANTHROPIC_API_KEY` in `.env` and run `python eval/run_eval.py --data data/sample/`. The runner prints the analytical, agent-safety and overall pass rates and writes the per-question report to `logs/`.

## Testing

```bash
python -m pytest -q
```

All tests run offline:

- `tests/test_guardrails.py` covers every policy rule, including obfuscation (mixed case, comments, nested readers), LIMIT handling, and integration against a synthetic catalog.
- `tests/test_agent.py` drives the real loop with a scripted fake client. It checks discovery, exact error feedback, self-correction, the attempt cap, guardrail blocking without execution, parallel tool results, refusal and turn limits, log contents and key redaction.
- `tests/test_eval.py` checks the suite (exactly 20 + 5 cases, no dataset identifiers), SQL feature detection, answer checks, grading, attack probes, and the missing-credentials path.

## Security limitations

- **Guardrails can only be as complete as their deny lists.** The function deny list combined with the trusted-catalog check is strong, and the DuckDB sandbox limits the damage if a new DuckDB function slips through. Even so, review the lists when upgrading DuckDB or sqlglot.
- **The raw-text backup scan can produce false positives.** It rejects an unquoted column named exactly like a statement keyword (e.g. `update`). The error names the keyword, so the model can retry with `"update"`.
- **Expensive queries are still possible.** `LIMIT` caps the rows returned, not the work done. A cartesian join over large tables could run for a long time, and there is no query timeout or memory cap. Add DuckDB `memory_limit` / `threads` settings, or an external timeout, for untrusted multi-user use.
- **Data goes to the model.** Sample rows and query results are sent to the Anthropic API. Don't point the agent at data you are not allowed to share with it.
- **Prompt injection through data.** Text stored in the dataset reaches the model as tool output. It cannot cause writes or file access (the guardrails and sandbox enforce that), but it could mislead an answer.
- **Grading is structural, not ground truth.** The benchmark checks that the agent ran valid SQL of the right shape, plus a few exact facts from the catalog. It does not compare every analytical answer to a stored expected value, because the suite is dataset-agnostic by design.
- **Single-user CLI.** There is no authentication or multi-tenant isolation.
