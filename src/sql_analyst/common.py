import re
from dataclasses import dataclass, field

from sql_analyst.config import Settings
from sql_analyst.db import QueryResult, ReadOnlyDB
from sql_analyst.guard import check_sql

SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    m = SQL_BLOCK_RE.search(text or "")
    return (m.group(1) if m else text or "").strip()


@dataclass
class Prediction:
    pipeline: str
    question: str
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    answer: str = ""
    attempts: int = 0
    error: str | None = None
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    unsupported_numbers: list[float] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)  # step names, for debugging / error analysis


class SQLRunner:
    """Guard + read-only execution, shared by both pipelines."""

    def __init__(self, db: ReadOnlyDB, settings: Settings):
        self.db, self.settings = db, settings

    def run(self, sql: str) -> tuple[str, QueryResult]:
        verdict = check_sql(sql, self.settings.allowed_tables, self.settings.max_rows)
        if not verdict.ok:
            return sql, QueryResult(error=f"Blocked by SQL guard: {verdict.reason}")
        return verdict.sql, self.db.execute(verdict.sql, self.settings.max_rows)
