"""Baseline: ONE agent in LangGraph. Writes SQL, runs it, repairs on error, then answers.

    write_sql ─► run_sql ─┬─► answer ─► END
        ▲                 ├─► (error, attempts left) ─┘
        └─────────────────┘
                          └─► give_up ─► END
"""

import time
from typing import TypedDict

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from sql_analyst.claims import unsupported_numbers
from sql_analyst.common import Prediction, SQLRunner, extract_sql
from sql_analyst.config import Settings
from sql_analyst.db import ReadOnlyDB
from sql_analyst.schema import SCHEMA_DOC

WRITE_PROMPT = """You are a data analyst who writes SQLite queries.

{schema}

Question: {question}
{feedback}
Return ONLY one SQLite SELECT query in a ```sql code block."""

ANSWER_PROMPT = """Question: {question}

SQL used:
{sql}

Query result:
{result}

Answer the question in 1-3 sentences using ONLY numbers that appear in the query result.
Do not do extra arithmetic. Format money as INR."""


class State(TypedDict, total=False):
    question: str
    sql: str
    columns: list[str]
    rows: list[tuple]
    error: str | None
    attempts: int
    answer: str
    trace: list[str]


class SingleAgentBaseline:
    name = "langgraph_single"

    def __init__(self, llm: BaseChatModel, db: ReadOnlyDB, settings: Settings):
        self.llm, self.settings = llm, settings
        self.runner = SQLRunner(db, settings)
        self.graph = self._build()

    def _build(self):
        def write_sql(s: State) -> State:
            feedback = ""
            if s.get("error"):
                feedback = f"\nYour previous query:\n{s['sql']}\nfailed with: {s['error']}\nFix it.\n"
            msg = self.llm.invoke(WRITE_PROMPT.format(schema=SCHEMA_DOC, question=s["question"], feedback=feedback))
            return {"sql": extract_sql(str(msg.content)), "attempts": s.get("attempts", 0) + 1,
                    "trace": s.get("trace", []) + ["write_sql"]}

        def run_sql(s: State) -> State:
            sql, res = self.runner.run(s["sql"])
            return {"sql": sql, "columns": res.columns, "rows": res.rows, "error": res.error,
                    "trace": s["trace"] + ["run_sql" if res.ok else "run_sql:error"]}

        def route(s: State) -> str:
            if not s.get("error"):
                return "answer"
            return "write_sql" if s["attempts"] < self.settings.max_sql_attempts else "give_up"

        def answer(s: State) -> State:
            from sql_analyst.db import QueryResult

            preview = QueryResult(s["columns"], s["rows"]).preview()
            msg = self.llm.invoke(ANSWER_PROMPT.format(question=s["question"], sql=s["sql"], result=preview))
            return {"answer": str(msg.content).strip(), "trace": s["trace"] + ["answer"]}

        def give_up(s: State) -> State:
            return {"answer": "I couldn't write a working query for that question.", "trace": s["trace"] + ["give_up"]}

        g = StateGraph(State)
        for n, f in [("write_sql", write_sql), ("run_sql", run_sql), ("answer", answer), ("give_up", give_up)]:
            g.add_node(n, f)
        g.add_edge(START, "write_sql")
        g.add_edge("write_sql", "run_sql")
        g.add_conditional_edges("run_sql", route)
        g.add_edge("answer", END)
        g.add_edge("give_up", END)
        return g.compile()

    def ask(self, question: str) -> Prediction:
        start = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            s = self.graph.invoke({"question": question, "trace": []})
        usage = list(cb.usage_metadata.values())
        rows = s.get("rows", [])
        return Prediction(
            pipeline=self.name, question=question, sql=s.get("sql", ""), columns=s.get("columns", []),
            rows=rows, answer=s.get("answer", ""), attempts=s.get("attempts", 0), error=s.get("error"),
            latency_s=time.perf_counter() - start,
            tokens_in=sum(u.get("input_tokens", 0) for u in usage),
            tokens_out=sum(u.get("output_tokens", 0) for u in usage),
            llm_calls=sum(1 for t in s["trace"] if t in ("write_sql", "answer")),
            unsupported_numbers=unsupported_numbers(s.get("answer", ""), rows, question) if not s.get("error") else [],
            trace=s["trace"],
        )
