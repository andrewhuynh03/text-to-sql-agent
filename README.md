# Text-to-SQL Data Analyst Agent with Read-Only Guardrails

> Work in progress. Full documentation arrives with the evaluation milestone.

## Quick start (so far)

```bash
py -m venv .venv                       # or: python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_sample_data.py    # downloads Chinook, exports CSVs to data/sample/
python main.py --data data/sample/     # mounts every file as a DuckDB view and lists them
```

## Ask questions (agent)

```bash
cp .env.example .env                   # then set ANTHROPIC_API_KEY (or run `ant auth login`)
python main.py                         # interactive session over data/sample/
python main.py -q "Which 5 genres have the most tracks?" -v
python -m pytest -q                    # guardrail + offline agent-loop tests
```

Each run appends structured events to `logs/agent-YYYYMMDD.jsonl`.
