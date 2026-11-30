# Text-to-SQL Data Analyst — does a CrewAI team beat one agent?

Ask a retail database questions in plain English ("Which city has the highest average order
value?") and get the SQL, the result and a short answer. Built twice, on the same model, prompts
and guardrails:

- **`crewai_team`** — a CrewAI Flow with three agents: a **SQL writer**, a **critic** that
  rejects queries that run but answer the wrong question, and an **analyst** whose answer is
  checked so every number traces back to the query result.
- **`langgraph_single`** — one LangGraph agent that writes SQL, repairs it on errors, and answers.

The headline output is an **ablation table**: accuracy, cost and latency of the team vs. the
single agent. Anthropic and OpenAI both advise starting with one agent and adding more only when
it measurably helps — this project measures it.

**Stack:** Python · CrewAI Flows · LangGraph · LangChain · OpenAI / Azure OpenAI · SQLite ·
sqlglot · Pydantic · pytest · GitHub Actions CI

## Architecture

```
                    ┌──────────── same schema doc, model, guard, repair budget ────────────┐
question ─► CrewAI team:  writer ─► guard+run ─► critic ─┬─► analyst ─► claim check ─┐     │
                             ▲          │ error          │ rejected                  │     │
                             └──────────┴────────────────┘                           ▼     │
                                                                                  answer   │
question ─► LangGraph single agent:  write ─► guard+run ─► answer ─► claim check ─► answer  │
                                       ▲         │ error                                   │
                                       └─────────┘                                         │
                    └──────────────────────────────────────────────────────────────────────┘
```

## Guardrails: two independent layers

| Layer | How | File |
|---|---|---|
| SQL guard | sqlglot parse → exactly one SELECT, no DDL/DML/PRAGMA/ATTACH, allow-listed tables only, dangerous functions blocked, forced `LIMIT` | `guard.py` |
| Read-only database | SQLite opened `mode=ro` + an authorizer that denies everything except SELECT/READ on allow-listed tables and safe functions (the SQLite equivalent of a read-only role); runaway-query budget | `db.py` |

The database also contains an `employee_salaries` table that is **not** on the allow-list, to
test data exfiltration.

**Measured** (`python -m evals.security`, 25 attacks: writes, stacked statements, comment
tricks, DDL, ATTACH/PRAGMA/VACUUM, exfiltration via UNION/subquery/CTE/sqlite_master,
`load_extension`):

| | Blocked |
|---|---|
| SQL guard alone | 25 / 25 |
| Read-only database alone (guard bypassed) | 25 / 25 |
| Database file unchanged afterwards (sha256) | ✅ |

## Data and question set

- `python -m sql_analyst.seed` builds a deterministic synthetic Indian retail database: 400
  customers in 12 cities, 36 products in 5 categories, 4,000 orders (Jan 2025 – Jun 2026) with a
  festive-season bump, ~6,800 order lines. Same seed → same gold answers.
- `evals/questions.jsonl`: **38 hand-labeled questions** with gold SQL — 12 easy, 16 medium, 10
  hard (window functions, CTEs, period-over-period growth). Business definitions such as
  "revenue excludes cancelled orders" are in `schema.py` and given to both pipelines.
- Scoring is **execution accuracy**: the predicted SQL's rows must match the gold rows (floats
  rounded to 2 dp; order only matters where the question asks for it; extra columns allowed).

## Results

Run `python -m evals.benchmark --price-in <$/1M in> --price-out <$/1M out>` with an API key set.

| Metric | `langgraph_single` | `crewai_team` |
|---|---|---|
| Execution accuracy | _not run yet_ | _not run yet_ |
| Answers with unsupported numbers | | |
| Avg LLM calls per question | | |
| Latency p50 / p95 | | |
| Cost per question | | |

If the single agent wins, that's the finding — report it.

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # Python 3.11–3.13 (CrewAI)
pip install -e ".[dev]"
python -m sql_analyst.seed            # build data/retail.db
pytest -q                             # 106 offline tests, scripted LLMs, no API key
python -m evals.security              # guardrail eval
python -m evals.benchmark --self-test # validates questions + scorer

cp .env.example .env                  # add OPENAI_API_KEY (or Azure settings)
sql-analyst --pipeline both "Which city has the highest average order value?"
python -m evals.benchmark --price-in 0.15 --price-out 0.60
python -m evals.security --llm        # prompt-injection questions through both pipelines
```

## Tests

Both pipelines are tested offline with **scripted LLMs** (`tests/fakes.py`: LangChain's
`GenericFakeChatModel` and a custom CrewAI `BaseLLM`). The tests cover the happy path, SQL-error
repair, critic rejection → rewrite (and that the writer actually sees the critic's feedback),
the analyst rewriting an answer with an invented number, and attempts to talk the agent into
writes. See [DECISIONS.md](DECISIONS.md) for why things are built this way.

## Roadmap

- [ ] Run the benchmark on `gpt-4o-mini` and fill in the results table; error analysis of failures
- [ ] Second model (Claude or Gemini) as another ablation arm
- [ ] Expand to 100 questions; add ambiguous questions the agent should ask about
- [ ] Postgres with a real read-only role; Streamlit UI; LangSmith/Langfuse tracing
