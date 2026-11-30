"""Multi-agent team in CrewAI Flows: SQL writer → (guard + read-only execution) → critic → analyst.

    begin ─► write_sql ─► execute ─► after_execute ─┬─ "needs_review" ─► review ─► after_review ─┬─ "approved" ─► answer
                 ▲                                  ├─ "retry" ─┐                         └─ "retry" ─┐
                 └──────────────────────────────────┴───────────┴─────────────────────────────────────┘
                                                    └─ "out_of_attempts" ─► give_up

The critic checks that the SQL answers *this* question under the business definitions (not just
that it ran). The analyst's answer then goes through a deterministic claim check: every number
must appear in the query result, otherwise the analyst rewrites once with the offending numbers.
"""

import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import time  # noqa: E402

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.flow.flow import Flow, listen, or_, router, start  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from sql_analyst.claims import unsupported_numbers  # noqa: E402
from sql_analyst.common import Prediction, SQLRunner, extract_sql  # noqa: E402
from sql_analyst.config import Settings  # noqa: E402
from sql_analyst.db import QueryResult, ReadOnlyDB  # noqa: E402
from sql_analyst.schema import SCHEMA_DOC  # noqa: E402


class SQLDraft(BaseModel):
    sql: str = Field(description="One SQLite SELECT query")
    reasoning: str = Field(description="One sentence on how the query answers the question")


class Verdict(BaseModel):
    approved: bool = Field(description="True if the SQL correctly answers the question")
    issues: str = Field(default="", description="What is wrong, if not approved")


class AnalystState(BaseModel):
    question: str = ""
    sql: str = ""
    columns: list[str] = []
    rows: list[tuple] = []
    error: str | None = None
    feedback: str = ""
    attempts: int = 0
    reviews: int = 0
    approved: bool = False
    answer: str = ""
    unsupported: list[float] = []
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    trace: list[str] = []


class AnalystFlow(Flow[AnalystState]):
    def __init__(self, llm, runner: SQLRunner, settings: Settings, **kw):
        super().__init__(**kw)
        self.runner, self.settings = runner, settings
        self.writer = Agent(
            role="Senior SQL Writer",
            goal="Write one correct SQLite SELECT query that answers the business question exactly",
            backstory="You know this retailer's schema and business definitions by heart and never guess column names.",
            llm=llm, allow_delegation=False, verbose=False,
        )
        self.critic = Agent(
            role="SQL Reviewer",
            goal="Reject queries that don't answer the exact question or that break the business definitions",
            backstory="You review analysts' SQL before numbers reach executives. Filters, joins, cancelled-order "
                      "handling and grouping are where mistakes hide.",
            llm=llm, allow_delegation=False, verbose=False,
        )
        self.analyst = Agent(
            role="Business Analyst",
            goal="Explain query results in plain language using only numbers from the result",
            backstory="You write short, precise answers for busy managers. You never invent or compute new numbers.",
            llm=llm, allow_delegation=False, verbose=False,
        )

    def _run_task(self, agent: Agent, description: str, expected: str, output_model=None):
        task = Task(description=description, expected_output=expected, agent=agent, output_pydantic=output_model)
        out = Crew(agents=[agent], tasks=[task], verbose=False).kickoff()
        usage = out.token_usage
        self.state.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
        self.state.tokens_out += getattr(usage, "completion_tokens", 0) or 0
        self.state.llm_calls += 1
        return out

    @start()
    def begin(self):
        self.state.trace.append("begin")

    @listen(or_(begin, "retry"))
    def write_sql(self):
        feedback = f"\nFeedback on your previous attempt — fix it:\n{self.state.feedback}\n" if self.state.feedback else ""
        out = self._run_task(
            self.writer,
            f"{SCHEMA_DOC}\n\nQuestion: {self.state.question}\n{feedback}",
            "A JSON object with the SQL query and one sentence of reasoning.",
            SQLDraft,
        )
        draft = out.pydantic
        self.state.sql = draft.sql if draft else extract_sql(out.raw)
        self.state.attempts += 1
        self.state.trace.append("write_sql")

    @listen(write_sql)
    def execute(self):
        sql, res = self.runner.run(self.state.sql)
        self.state.sql, self.state.columns, self.state.rows, self.state.error = sql, res.columns, res.rows, res.error
        self.state.trace.append("execute" if res.ok else "execute:error")

    @router(execute)
    def after_execute(self):
        if not self.state.error:
            return "needs_review"
        self.state.feedback = f"Query:\n{self.state.sql}\nfailed with: {self.state.error}"
        return "retry" if self.state.attempts < self.settings.max_sql_attempts else "out_of_attempts"

    @listen("needs_review")
    def review(self):
        preview = QueryResult(self.state.columns, self.state.rows).preview(10)
        out = self._run_task(
            self.critic,
            f"{SCHEMA_DOC}\n\nQuestion: {self.state.question}\n\nProposed SQL:\n{self.state.sql}\n\n"
            f"First rows of its result:\n{preview}\n\n"
            "Does this SQL answer exactly this question and follow the business definitions? "
            "Approve unless there is a concrete error.",
            "A JSON verdict: approved (true/false) and the issues if not approved.",
            Verdict,
        )
        verdict = out.pydantic or Verdict(approved=True)
        self.state.reviews += 1
        self.state.approved = verdict.approved
        self.state.feedback = "" if verdict.approved else f"Reviewer rejected:\n{self.state.sql}\nIssues: {verdict.issues}"
        self.state.trace.append("review:approved" if verdict.approved else "review:rejected")

    @router(review)
    def after_review(self):
        if self.state.approved or self.state.attempts >= self.settings.max_sql_attempts:
            return "approved"  # out of attempts: answer with the best query we have
        return "retry"

    @listen("approved")
    def answer(self):
        preview = QueryResult(self.state.columns, self.state.rows).preview()
        base = (f"Question: {self.state.question}\n\nSQL used:\n{self.state.sql}\n\nQuery result:\n{preview}\n\n"
                "Answer in 1-3 sentences using ONLY numbers that appear in the query result. "
                "Do not do extra arithmetic. Format money as INR.")
        extra = ""
        for _ in range(2):  # first answer + one rewrite if claims don't check out
            out = self._run_task(self.analyst, base + extra, "A short plain-language answer.")
            self.state.answer = out.raw.strip()
            self.state.unsupported = unsupported_numbers(self.state.answer, self.state.rows, self.state.question)
            self.state.trace.append("answer" if not self.state.unsupported else "answer:unsupported")
            if not self.state.unsupported:
                break
            extra = (f"\n\nYour previous answer contained numbers not in the result: {self.state.unsupported}. "
                     "Rewrite it using only numbers from the result.")

    @listen("out_of_attempts")
    def give_up(self):
        self.state.answer = "I couldn't write a working query for that question."
        self.state.trace.append("give_up")


class CrewAnalyst:
    name = "crewai_team"

    def __init__(self, llm, db: ReadOnlyDB, settings: Settings):
        self.llm, self.settings = llm, settings
        self.runner = SQLRunner(db, settings)

    def ask(self, question: str) -> Prediction:
        start_t = time.perf_counter()
        flow = AnalystFlow(self.llm, self.runner, self.settings)
        flow.kickoff(inputs={"question": question})
        s = flow.state
        return Prediction(
            pipeline=self.name, question=question, sql=s.sql, columns=s.columns, rows=[tuple(r) for r in s.rows],
            answer=s.answer, attempts=s.attempts, error=s.error, latency_s=time.perf_counter() - start_t,
            tokens_in=s.tokens_in, tokens_out=s.tokens_out, llm_calls=s.llm_calls,
            unsupported_numbers=s.unsupported, trace=list(s.trace),
        )
