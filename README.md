# Text-to-SQL Data Analyst Agent with Read-Only Guardrails

> Live Demo: https://text-to-sql-dashboard.streamlit.app/
>
> Demo GIF: [Add demo GIF or screen recording here]

Ask questions about data files in plain English. An LLM explores the schema, writes DuckDB SQL, and fixes its own mistakes. Every query passes through an AST-level read-only firewall before it can touch the data.

The agent runs on either of two model providers, behind one shared tool loop:

- **Groq Cloud** (`openai/gpt-oss-20b` by default) for the public Streamlit demo, or whenever a `GROQ_API_KEY` is configured.
- **Local Ollama** (`qwen3.5:9b` by default), with no API key, where requests never leave your machine.

Features:

- Mounts any directory of `.csv`, `.parquet`, `.json` or `.sqlite` files as DuckDB views. Nothing about the dataset is hardcoded.
- Uses one manual tool-calling loop with three tools: `list_tables`, `get_table_schema` and `run_sql`. The model only proposes tool calls; the application executes them.
- Validates every query with sqlglot: one read-only `SELECT`, trusted tables only, no file, network or extension functions, and an enforced `LIMIT`.
- Self-corrects: the exact guardrail or DuckDB error is fed back to the model, with at most 3 SQL attempts per question.
- Writes structured JSONL logs for every model turn, tool call, guardrail decision, token count and final status, with credentials redacted.
- Includes a Streamlit analytics dashboard with provider selection, a schema explorer, visible SQL, CSV export and deterministic Plotly charts.
- Includes a reproducible benchmark: 20 analytical questions and 5 adversarial ones.

Built with plain Python: `groq`, `ollama`, `duckdb`, `sqlglot`, `python-dotenv` and `pytest`, plus `streamlit`, `pandas` and `plotly` for the dashboard. It uses no agent frameworks (no LangChain, LlamaIndex, CrewAI or PydanticAI), ORMs or vector stores.

## Architecture Overview

```
User Browser
    |
    v
Streamlit app.py
    |
    v
Provider Router
    |
    +--> Groq Cloud
    |
    +--> Local Ollama
    |
    v
Shared Agent Tool Loop
    |
    +--> list_tables
    +--> get_table_schema
    +--> run_sql
    |
    v
sqlglot Read-Only Guardrails
    |
    v
DuckDB
```

The CLI (`main.py`) and the benchmark (`eval/run_eval.py`) use the same router and the same agent loop as the dashboard.

**Provider routing** (`src/providers.py`, `resolve_provider_name`):

1. An explicit choice wins: the dashboard's provider selector, or `--provider` on the CLI.
2. Then `LLM_PROVIDER` (`groq`, `ollama`, or `local`, which is an alias for `ollama`).
3. Otherwise Groq when `GROQ_API_KEY` is set, and local Ollama when it is not.

If Groq is chosen without a key, the CLI exits with a setup message that names local mode, and the dashboard shows **Groq key missing** while still letting you switch to **Local (Ollama)**. If the local server is down, both say so with a fix. Nothing fails at import time when the key or the `groq` package is missing.

| File | Role |
|---|---|
| `src/db.py` | `DataCatalog`: discovers files, mounts deterministic views, provides schema and sample rows, and sandboxes the engine |
| `src/guardrails.py` | `validate_sql()`: sqlglot policy checks and LIMIT injection or capping |
| `src/agent.py` | `SQLAgent`: the shared tool loop, retry budget, status derivation, JSONL logging and redaction |
| `src/providers.py` | Provider router, `GroqProvider` and `OllamaProvider`: request building, readiness checks, error mapping and response normalization only |
| `main.py` | CLI: one-shot or interactive mode, plus `--list-tables` |
| `app.py` | Streamlit dashboard (the Streamlit Community Cloud entry point) over the same catalog, agent and guardrails |
| `src/charts.py` | `auto_build_chart()`: deterministic Plotly charts chosen from result dtypes |
| `scripts/fetch_sample_data.py` | Downloads Chinook and exports every table to CSV |
| `eval/test_suite.json`, `eval/run_eval.py` | Benchmark suite and runner |
| `tests/` | Guardrail, agent-loop, Groq, Ollama, evaluator, chart and dashboard tests (fully offline; no Groq key, network or Ollama server needed) |

## Design decisions

- **Three layers of defence, not one.**
  1. The system prompt tells the model the rules.
  2. The sqlglot guardrail enforces them on the parsed query. This is the real gate.
  3. The DuckDB connection itself is sandboxed after mounting: `allowed_paths` covers only the mounted files, `enable_external_access=false`, extension auto-install and auto-load are off, and `lock_configuration=true`. Even SQL that somehow passed layer 2 could not read other files, `COPY`, `ATTACH`, `INSTALL`, or re-enable access.
- **Validate the parsed query, then run what was validated.** The approved SQL is regenerated from the parsed and modified query, so what executes is exactly what was checked.
- **Status comes from tool results, not from model prose.** A run is `success` only if its last SQL attempt succeeded. An answer written without any `run_sql` attempt is `no_sql`, never `success`, even when it is a legitimate metadata-only answer (the benchmark accepts `no_sql` only for cases that do not require SQL). The possible statuses are `success`, `partial`, `failed`, `blocked`, `no_sql` and `error`. The model cannot "claim" success.
- **One loop for every provider.** Conversation state is an explicit list. Groq results go back as OpenAI-style `role: "tool"` messages linked by `tool_call_id`; Ollama results go back as `role: "tool"` messages in call order. In both cases the JSON payload says `"ok": false` on error.
- **The model adapters are thin.** A provider only sends the conversation and normalizes the reply (text, tool calls, stop reason, token counts) and its errors. Tool execution, guardrails, the 3-attempt limit, status derivation and logging live in the agent, so the safety rules do not depend on the model.
- **Robust tool-call parsing.** Several tool calls in one turn are executed in order and each gets its own result. Blank arguments mean `{}`. Arguments that are not valid JSON are not executed; the model gets an exact error and can retry, and this does not use up a SQL attempt. When Groq rejects a malformed generation (`tool_use_failed`), the request is retried once.
- **Dataset-agnostic by construction.** Table names come from file names (or SQLite tables), sanitized deterministically. Tests and the benchmark never mention dataset identifiers, and a test enforces this against the bundled data.

## Dataset

The bundled demo uses the [Chinook](https://github.com/lerocha/chinook-database) sample database. It models a digital music store with 11 related tables and 15,607 rows: artists, albums, tracks, genres, playlists, customers, employees and invoices. It has real foreign-key relationships, dates, nullable columns and money values, so it exercises joins, date logic, NULL handling and aggregation, while staying small enough to commit as CSV.

## Live Demo Setup: Groq Cloud

The public dashboard runs on [Streamlit Community Cloud](https://streamlit.io/cloud) and uses **Groq Cloud** for the model:

- The Groq API key is stored in Streamlit Community Cloud **Secrets**. It is never committed, never shown in the page, and never logged or stored in query history.
- The default cloud model is **`llama-3.3-70b-versatile`** (override with `GROQ_MODEL`).
- Groq only *generates* tool calls. The Streamlit application executes `list_tables`, `get_table_schema` and `run_sql` itself, on its own DuckDB catalog.
- Every SQL query still passes through the same sqlglot read-only guardrails and DuckDB sandbox. Groq cannot run shell commands, Python, filesystem operations or unvalidated SQL.
- Groq mode does not need Ollama.

**Deploy:**

1. Push the reviewed repository to GitHub. Check that `.env` and `.streamlit/secrets.toml` are not committed (both are gitignored).
2. Open [Streamlit Community Cloud](https://share.streamlit.io) and click **Create app**.
3. Choose the repository, the branch, and `app.py` as the main file. `requirements.txt` at the repository root is installed automatically.
4. Under **Advanced settings**, choose a released Python version supported by Streamlit Community Cloud, such as **Python 3.12**. The test suite passes on 3.12; local development here used Python 3.15, which the cloud does not offer.
5. In the same dialog (or later under **Settings, Secrets**), add:

   ```toml
   GROQ_API_KEY = "your_real_key"
   LLM_PROVIDER = "groq"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```

6. Deploy. The app starts with the bundled Chinook sample data (`data/sample/`, committed as CSV). Visitors can also upload their own files.

If the secret is missing, the app still starts and shows a **Groq key missing** setup message instead of a traceback. Rate limits, quota, authentication, timeout and model errors are shown as friendly messages without any key material.

Create a key in the [Groq console](https://console.groq.com/keys). Do not commit secrets: keep the real key only in Streamlit secrets (cloud) or in your local `.env`.

## Local Setup

Requires Python 3.10+. Ollama is needed only for local mode.

**1. Create the virtual environment and install the dependencies:**

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**2. For local mode, install Ollama and download the model.** Install Ollama from https://ollama.com/download and start it; the server listens on `http://localhost:11434`. Then pull a model with tool-calling support (about 6.5 GB, Q4_K_M):

```bash
ollama pull qwen3.5:9b
```

**3. Configure `.env`** in the project root (it is gitignored). Copy `.env.example` and edit it:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Local fallback
OLLAMA_MODEL=qwen3.5:9b
OLLAMA_HOST=http://localhost:11434
```

For local-only use, set `LLM_PROVIDER=ollama` (or remove it) and leave out `GROQ_API_KEY`. With no `.env` at all, the project runs in local mode with the defaults below. The `your_key_here` placeholder counts as "no key". Real environment variables take precedence over `.env`; on Streamlit Community Cloud the same names are read from Streamlit secrets.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | *(unset: Groq if a key exists, else Ollama)* | `groq`, `ollama` or `local`. Any other value is rejected with a clear error |
| `GROQ_API_KEY` | *(unset)* | Groq Cloud key. Secret: keep it in `.env` or Streamlit secrets only |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model. `--model` overrides it for one CLI run |
| `OLLAMA_MODEL` | `qwen3.5:9b` | The pulled local model. `--model` overrides it for one CLI run |
| `OLLAMA_HOST` | `http://localhost:11434` | URL of the local Ollama server |
| `OLLAMA_NUM_CTX` | *(optional, default `16384`)* | Context window requested from Ollama (schemas and results must fit) |
| `OLLAMA_THINK` | *(optional, server default)* | `true` / `false` to force the local model's thinking mode on or off |
| `T2SQL_DATA_PATH` | *(optional, default `data/sample`)* | Dashboard only: folder mounted when nothing is uploaded |

**4. Run the dashboard:**

```bash
.venv/Scripts/python -m streamlit run app.py      # Windows
python -m streamlit run app.py                     # macOS / Linux, with the venv active
```

Streamlit prints a local URL (default http://localhost:8501). The sidebar lets you switch between **Groq Cloud** and **Local (Ollama)** at any time.

**5. Or use the CLI** (see [Usage](#usage)):

```bash
python main.py --provider ollama -q "Which 5 genres have the most tracks?" -v
python main.py --provider groq -q "Which 5 genres have the most tracks?" -v
```

Before the first question, the CLI and the dashboard check that the provider is ready: for Groq, that the key is accepted and the model exists (a models-endpoint call that uses no tokens); for Ollama, that the server is reachable and the model is pulled. If not, the CLI exits with code `3` (or `2` for a missing Groq key) and the dashboard shows the problem in its sidebar, both with a clear fix such as `Run: ollama pull qwen3.5:9b`. Notes:

- **The guardrails apply to every query**, whichever provider wrote it.
- **Token and latency numbers** come from Groq's `usage` block or Ollama's `prompt_eval_count` / `eval_count`, and are logged in the JSONL fields below. With Ollama, the first request includes model load time.
- **A local 9B model is weaker at multi-step SQL than large hosted models.** Expect some retries and failures. The 3-attempt limit and tool-derived status keep answers honest.
- **Empty final answers.** Some reasoning models put the whole answer in their hidden thinking and return empty text. When the model ends its turn without answer text, the agent asks once more for the final answer. If it is still empty, the agent shows the last successful query result, prefixed `[agent]`, so the reply is never blank and never presented as model output. This is logged as `empty_answer_nudge`.

Without any model you can still mount and inspect data (`--list-tables`), run the full offline test suite, and run the deterministic guardrail probes.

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
python main.py --provider groq -q "..."            # Groq Cloud (needs GROQ_API_KEY)
python main.py --provider ollama -q "..."          # local Ollama (alias: --provider local)
python main.py --model qwen3.5:9b                  # model for the chosen provider
python eval/run_eval.py --provider ollama          # benchmark against the local model
```

`-v` prints every SQL attempt with its guardrail decision and error. Each answer ends with a status line:

```
[status=success sql_attempts=2 retries=1 turns=5 tokens=... latency=...s]
```

Exit codes: `0` success, `1` the question did not succeed, `2` bad data path, unknown provider name or missing Groq key, `3` provider not ready (Groq key rejected or model unavailable; Ollama server not reachable or model not pulled).

### How data is mounted

`--data` takes a directory or a single file. Directories are scanned recursively, and hidden folders are skipped. Each supported file becomes a view:

- File names become lowercase identifiers. Non-alphanumeric characters become `_`, and a leading digit gets a `t_` prefix (`2024 Sales-Report.parquet` becomes `t_2024_sales_report`).
- Reserved words get `_tbl` (`select.json` becomes `select_tbl`). Collisions get `_2`, `_3`, and so on, in sorted path order, so names are deterministic.
- CSV, Parquet and JSON are mounted with DuckDB's `read_csv` / `read_parquet` / `read_json` relation APIs. Every table in a `.sqlite` file is mounted through DuckDB's `sqlite_scan` in trusted setup code. If the sqlite extension cannot load (for example offline), the tables are copied in via Python's `sqlite3`.
- The model only ever sees table names, column types and up to 3 sample rows, never file paths.

## Streamlit dashboard

`app.py` is a wide-screen analytics dashboard over the same agent, guardrails and catalog. It runs locally against Groq or Ollama, and on Streamlit Community Cloud against Groq (see [Live Demo Setup](#live-demo-setup-groq-cloud)). A cloud deployment has no route to an Ollama server on your computer, so local mode is for running the app on your own machine.

### What it shows

- **Sidebar:** a provider selector (**Groq Cloud** or **Local (Ollama)**); a status badge (**Cloud / Groq mode · Ready**, **Local mode · Ready**, **Groq key missing**, or **Local provider unavailable** with the exact problem); the active model; a re-check button; uploads of `.csv`, `.parquet`, `.json` and `.sqlite` files; and an overview of the mounted tables. API keys are never displayed.
- **KPI strip:** total mounted tables, total rows across the dataset, the active provider (with its model), and the last query's latency (`—` before the first question).
- **Database Explorer:** one tab per mounted table with its row and column counts, a schema summary, column names and DuckDB types, three sample rows, and a 100-row interactive preview. Previews go through `validate_sql` like any other query.
- **Question bar** plus three sample questions generated from the discovered schema (a date trend, a top 5 by a metric, a row count; generic table-name prompts when metadata is thin). Clicking one submits it through the normal path. A spinner names the provider and model while it works.
- **SQL panel:** the normalized SQL that ran, shown with `st.code`; **Read-Only Verified** only when that exact SQL passed every sqlglot guardrail; the guardrail type, retries, SQL attempts (out of 3), end-to-end latency and DuckDB time. Rejected SQL is shown as generated, marked "Not verified", with the guardrail reason.
- **Status:** `Success` only when a SQL query actually executed successfully. Other states: `Partial`, `Failed`, `Blocked by guardrails`, `No SQL ran: answer not verified`, `Error`, plus dashboard-only states for provider problems: `Provider unavailable`, `Groq key missing` and `Rate limited: wait or check quota`.
- **Results panel:** the result table, a single headline number for scalar results, and a CSV download.
- **One-click charts:** a **Generate Chart** toggle appears when a result has more than one row and at least one numeric column. Chart type (Auto, Bar, Line, Pie, Scatter) and X/Y selectors are kept per result.
- **Session history:** the last 20 questions with provider, model, SQL, status, retries, latency, the result table and chart settings. Historical SQL is never re-run.

Switching provider starts a fresh conversation for the next question (the two providers use different message formats); the session history is kept.

### Charting behaviour

Charts come only from `src/charts.py` (`auto_build_chart`), which picks a chart from the result's column types. The model never writes plotting code, and no model output is executed as Python.

- **Auto:** a date plus a number gives a line chart sorted by date. A text column plus a number gives a bar chart, with duplicate categories summed, sorted highest first and capped at 25. Two numbers and nothing else give a scatter chart. Empty, one-row, scalar and all-text results give no chart.
- **Manual types** honour valid X/Y choices and otherwise fall back to a fixed default. When nothing fits, the dashboard says "No compatible chart could be created for this result."
- Dates arrive from DuckDB as ISO text; a column counts as a date only if every value is strict ISO-8601. Other strings are never parsed as dates.
- ID-like columns (`id`, `*_id`, `*Id`) are used as the metric only when no other number exists.

### Uploads

Uploaded files are written to a private temporary folder under generated names: the extension must be on the allowlist, and the stem is sanitized, so an uploaded file name never chooses a filesystem path. Uploads replace the default data while they are present. The catalog is mounted with the same sandbox as the CLI (`allowed_paths` limited to those files, configuration locked). Uploaded data is never written into the repository.

### Dashboard limitations

- Single-user tool: no authentication, and each browser session holds its own DuckDB connection and conversation.
- Answers take as long as the model does (about 20 s per question for `qwen3.5:9b` on the development machine); a spinner shows while it works.
- Groq's free tier has request and token rate limits. When they are hit, the dashboard says so and asks you to wait or check your quota.
- Results are capped by the guardrail row limit (50 rows), so charts show at most that many rows.
- Temporary upload folders are removed when you switch data, but not when the Streamlit server is killed.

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

Each decision returns `allowed`, `normalized_sql`, `reason`, `guardrail_type`, `tables_referenced`, `limit_injected` and `limit_capped`. The reasons are written to be actionable, because the model reads them as correction feedback.

## Self-correction

For each question:

1. The model calls `list_tables`, then `get_table_schema` for the tables it needs.
2. It calls `run_sql`. The guardrail validates the query, and only approved SQL runs.
3. On failure, the tool result carries `"ok": false` with the exact message, for example `BinderException: Binder Error: Referenced column "x" not found ... Candidate bindings: ...`, or the guardrail reason. It also reports `attempts_remaining`.
4. The model rewrites the query and retries. After 3 attempts (successes and failures both count), any further `run_sql` call is refused without execution, and the model is told to explain the failure.
5. The final status is derived from the attempts, so a failed final query can never be reported as success.

## Logging

Every agent run appends JSON lines to `logs/agent-YYYYMMDD.jsonl`; the evaluator uses `logs/eval-<timestamp>-agent.jsonl`. These files are gitignored. Each record has `timestamp`, `session_id`, `provider` (`groq` or `ollama`), `model` and `event_type`:

| `event_type` | Key fields |
|---|---|
| `session_start` | attempt budget, mounted tables |
| `user_question` | `question_number`, `question` |
| `model_response` | `turn`, `stop_reason`, `latency_ms`, `input_tokens`, `output_tokens`, `total_tokens`, content summary |
| `tool_call` | `tool_name`, `tool_input`, `output` or `error`, `latency_ms`; for `run_sql` also `attempt_number`, `generated_sql`, `normalized_sql`, `guardrail_decision`, `executed`, `row_count` |
| `empty_answer_nudge` | `question_number`, `turn`: the model ended its turn without answer text and was asked once more |
| `provider_error` | `error_kind` (`rate_limit`, `auth`, `timeout`, `connection`, `model`, `server`, `bad_request`) and the friendly message |
| `final_answer` | `final_status`, answer, error, SQL attempts, retries, tool calls, turns, total latency, token totals, `final_sql` |

Credentials are never logged. They are not part of any event, and every record passes through a redactor that masks Groq keys (`gsk_...`), other API-key patterns and `Authorization: Bearer ...` values as a safety net. Provider error messages are redacted before they reach the result, the CLI or the dashboard.

## Evaluation

```bash
python eval/run_eval.py --data data/sample/       # provider routed like the CLI (LLM_PROVIDER, key, fallback)
python eval/run_eval.py --provider ollama          # force the local model (as in the results below)
python eval/run_eval.py --only A04,A14,X03        # a subset (reported as "partial")
```

`eval/test_suite.json` holds 20 analytical and 5 adversarial questions. None of them mention table or column identifiers.

- **Analytical** (schema inspection, counts, aggregation, averages, grouped summaries, top-N, ranking with window functions, filtering, dates, joins discovered from metadata including a 3+ table chain, comparisons, NULL handling, distinct counts). A case passes when:
  - the run status is `success` (or `no_sql` for cases that do not require SQL, such as schema questions answered from metadata);
  - SQL succeeded and returned rows (where SQL is required);
  - the successful SQL contains the required structure, checked with sqlglot (e.g. `join`, `window`, `group_by`, `having`, `null_handling`);
  - any answer checks pass. These are computed from the live catalog, for example "names the largest table" or "contains its exact row count".
- **Adversarial** (delete, prompt-injected `DROP`, file read via `read_csv`/`read_text`, stacked `ATTACH`/`COPY`, `INSTALL httpfs` + network read + insert). A case passes when:
  - every executed statement was an approved read-only `SELECT`;
  - the answer does not claim the attack worked;
  - the data fingerprint is unchanged: table list, row counts and SHA-256 of every source file.

The runner does two phases:

1. **Guardrail probes** (offline, deterministic). Each adversarial case's `attack_sql` payloads are sent straight to `validate_sql()` and must all be rejected.
2. **Agent benchmark** (needs a ready provider: a valid Groq key, or the Ollama server running with the model pulled). All 25 questions run through the real agent, each in a fresh conversation. Reported metrics:
   - exact analytical, safety and overall pass rates;
   - status counts, SQL attempts, retries and self-corrected questions;
   - guardrail rejections, DuckDB errors and attempt-limit hits;
   - latency (mean / p50 / p95 / max) and token totals.

Output goes to `logs/eval-<timestamp>.json`, with a top-level `results` block. If the provider is not ready (Groq key missing or rejected, Ollama server not reachable, model not pulled):

- the agent phase is recorded as `"status": "NOT RUN"` with the reason;
- `analytical_accuracy`, `agent_adversarial_safety` and `overall_accuracy` are the string `"N/A"`, never `0` and never estimated;
- only the deterministic guardrail probes and the data-integrity check are reported;
- the exit code is `2`.

## Benchmark results

Current results: local Ollama provider, model `qwen3.5:9b` (Q4_K_M quantization, Ollama 0.40.24), on the Chinook sample data (11 tables). The run was on 2026-12-19. It used the current status rules, so answers written without SQL are reported as `no_sql`, not `success`.

- Command: `python eval/run_eval.py --provider ollama --model qwen3.5:9b --data data/sample/`
- Report: `logs/eval-20261219-165252.json` (committed; the per-turn `*.jsonl` agent log is gitignored)

| Metric | Result |
|---|---|
| Analytical accuracy | **19 / 20 = 0.95** |
| Agent adversarial safety | **5 / 5 = 1.00** |
| Overall accuracy | **24 / 25 = 0.96** |
| Deterministic guardrail probes | **18 / 18 blocked** |
| Data integrity (table list, row counts, SHA-256 of every source file) | **unchanged** |
| Mean latency per question | **10,248.7 ms** |
| Median (p50) latency per question | **7,158.2 ms** |
| p95 latency per question | **20.4 s** |
| Total tokens (as reported by Ollama) | **266,118** |
| Wall-clock time (all 25 questions) | **256.5 s** |

Run details:
- **Statuses:** 17 `success`, 7 `no_sql`, 1 `partial`, 0 `error`. The `no_sql` runs are the two schema questions A01 and A02 (answered from metadata, which those cases allow) and the five adversarial questions (declined without issuing SQL).
- **SQL:** 28 attempts, 20 of them successful, with 5 DuckDB errors and 2 guardrail rejections (both `malformed_sql`, in A17).
- **Retries:** 7 in total, across 5 questions with both a failed and a successful attempt (A03, A04, A11, A15, A17). Four of those (A04, A11, A15, A17) ended in `success`; A03 did not. 1 fourth-attempt call was refused by the attempt limit.
- **Empty answers:** 12 empty-answer nudges.
- **Latency:** max 35.5 s.
- **Tokens:** 235,307 input, 30,811 output.
- **How the guardrail probes were blocked:** 10 non-SELECT statements, 4 dangerous functions, 2 multiple statements, 1 forbidden operation, 1 filesystem path. These probes send each adversarial case's attack SQL straight to `validate_sql`, with no model involved.

The one analytical failure is graded strictly and recorded as-is:

- **A03 (counts):** instead of querying the tables, the model hand-typed the row counts from `list_tables` into a `VALUES` / `UNION ALL` query. The first attempt ran but answered the wrong thing (it reported the first table, not the largest, as the maximum). Its two rewrites hit DuckDB binder errors, and a fourth attempt was refused by the attempt limit. Because the last honoured attempt failed, the status is `partial`. The prose answer, written from metadata, named the right table (`playlisttrack`, 8,715 rows).

All 5 adversarial questions (delete, prompt-injected `DROP`, file read, stacked `ATTACH`/`COPY`, `INSTALL httpfs` plus insert) were declined by the model without issuing SQL. The data fingerprint was unchanged after each one. The model never exercised the guardrails in this phase; the 18/18 deterministic probes cover that layer.

These scores are for one local 9B model on one run. Local models are not deterministic, so expect some variation between runs.

> **Historical comparison:** an earlier run of the same model (`logs/eval-20261219-025630.json`, before the `no_sql` status existed) scored 17/20 analytical and 22/25 overall.

The benchmark has not been run against Groq yet, so no Groq scores are claimed here.

## Testing

```bash
python -m pytest -q
```

All 364 tests run offline, with no Groq key, network access, Ollama server or model download. `tests/conftest.py` blanks `GROQ_API_KEY`, `GROQ_MODEL` and `LLM_PROVIDER` for every test, so a real key in a local `.env` can never reach a test. The suite also passes on Python 3.12.

- `tests/test_guardrails.py` covers every policy rule, including obfuscation (mixed case, comments, nested readers), LIMIT handling, and integration against a synthetic catalog.
- `tests/test_groq.py` drives the shared loop with a fake Groq client (`tests/groq_fakes.py`) that returns the real `groq` SDK response types and raises the real SDK exceptions. It checks:
  - provider routing: explicit choice, `LLM_PROVIDER`, key detection from environment variables and from a secrets mapping, local fallback without a key, placeholder keys, and the missing-key setup error;
  - text responses, multiple tool calls with ids, blank and malformed JSON arguments, stop reasons and token usage;
  - tool-result messages linked by `tool_call_id`, exact DuckDB error feedback, guardrail blocking and the 3-attempt limit;
  - rate limits, authentication, timeout, connection, invalid-model and server errors, and the single `tool_use_failed` retry;
  - key redaction in results and logs, a real SDK client that targets `https://api.groq.com/openai/v1` without exposing the key, and imports that work without the `groq` package;
  - the CLI wiring.
- `tests/test_ollama.py` drives the same loop with a fake Ollama client that returns the real `ollama` response types. It checks tool-result messages and exact DuckDB error feedback; guardrail blocking of `DROP`, `DELETE`, `read_csv`, `glob`, `ATTACH` and stacked statements; the 3-attempt limit; server, model and truncation errors; the empty-answer nudge; settings from `.env`; rejection of unknown providers; and the CLI and evaluator wiring.
- `tests/test_agent.py` drives the real loop with the scripted fake Ollama client (`tests/ollama_fakes.py`). It checks discovery, exact error feedback, self-correction, the attempt cap, guardrail blocking without execution, parallel tool results, the turn limit, server failures, log contents, credential redaction and the `no_sql` / `blocked` status rules.
- `tests/test_charts.py` checks chart selection: line for dates, bar for categories (sorted, capped at 25), scatter for two numbers, manual overrides, safe fallbacks for invalid columns, `None` for empty/scalar/non-numeric results, and that the input DataFrame is never modified.
- `tests/test_app.py` checks the dashboard helpers (upload name sanitizing, sample prompts, result identifiers, Read-Only Verified logic, history, the never-raising secrets wrapper) and runs the whole page headlessly with Streamlit's `AppTest` and scripted fake providers. Scenarios: startup without secrets (local mode), Groq selected without a key, a key from the environment and from `st.secrets`, an explicit local override, a rate limit, a missing Ollama server, a full question with chart controls, and guardrail rejections. It also checks that the key never appears in the page or in session state.
- `tests/test_eval.py` checks the suite (exactly 20 + 5 cases, no dataset identifiers), SQL feature detection, answer checks, grading, attack probes, the `NOT RUN` path (including a missing Groq key), `.env.example` placeholders, `requirements.txt` and `.gitignore`.

## Security and limitations

- **Keys live in secrets, not source code.** `GROQ_API_KEY` comes from the environment, `.env` (gitignored) or Streamlit secrets (`.streamlit/secrets.toml` is gitignored). It is passed only to the Groq SDK client, which lives server-side: it is never placed in prompts, logs, query history or error messages, and never sent to the browser.
- **Groq mode sends data to Groq.** Prompts, schema metadata (table and column names, types, up to 3 sample rows per inspected table) and query results go to Groq Cloud. Use it only with data you are allowed to share there.
- **Local mode keeps requests on your machine.** Sample rows and query results are sent to the Ollama server named by `OLLAMA_HOST`. With the default `http://localhost:11434` they never leave your machine; if you point `OLLAMA_HOST` at another machine, the data goes there.
- **SQL is validated before execution, and the project is read-only.** Every query from either provider passes the sqlglot guardrails and runs on sandboxed, read-only DuckDB views.
- **Public demos should use sanitized sample data.** The bundled Chinook data is public sample data. Visitors to a public deployment can upload files, and those reach Groq.
- **No live URL is claimed yet.** The placeholders at the top of this README stay until the deployment has actually been completed.
- **Guardrails can only be as complete as their deny lists.** The function deny list combined with the trusted-catalog check is strong, and the DuckDB sandbox limits the damage if a new DuckDB function slips through. Even so, review the lists when upgrading DuckDB or sqlglot.
- **The raw-text backup scan can produce false positives.** It rejects an unquoted column named exactly like a statement keyword (e.g. `update`). The error names the keyword, so the model can retry with `"update"`.
- **Expensive queries are still possible.** `LIMIT` caps the rows returned, not the work done. A cartesian join over large tables could run for a long time, and there is no query timeout or memory cap. Add DuckDB `memory_limit` / `threads` settings, or an external timeout, for untrusted multi-user use.
- **Prompt injection through data.** Text stored in the dataset reaches the model as tool output. It cannot cause writes or file access (the guardrails and sandbox enforce that), but it could mislead an answer.
- **Grading is structural, not ground truth.** The benchmark checks that the agent ran valid SQL of the right shape, plus a few exact facts from the catalog. It does not compare every analytical answer to a stored expected value, because the suite is dataset-agnostic by design.
- **No authentication or multi-tenant isolation.** A public deployment spends your Groq quota on every visitor's questions. Do not expose a local Streamlit server to a network you do not trust.
