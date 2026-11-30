"""Read-only database access — the second line of defence behind the SQL guard.

Even if a destructive statement got past `guard.py`, this connection cannot write:
  1. SQLite is opened with `mode=ro` (the file handle itself is read-only), and
  2. an authorizer callback denies every action except SELECT/READ on allow-listed tables
     and a list of safe functions — the SQLite equivalent of a read-only database role.
A progress handler also aborts runaway queries.
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

SAFE_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "total", "round", "abs", "coalesce", "ifnull", "nullif",
    "lower", "upper", "length", "substr", "substring", "trim", "ltrim", "rtrim", "replace", "instr",
    "date", "time", "datetime", "julianday", "strftime", "cast", "group_concat", "printf", "format",
    "iif", "like", "glob", "min", "max", "row_number", "rank", "dense_rank", "lag", "lead",
    "ntile", "percent_rank", "cume_dist", "first_value", "last_value", "typeof", "unixepoch",
}
MAX_VM_STEPS = 50_000_000  # progress handler budget (~ a few seconds)


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def preview(self, n: int = 15) -> str:
        if self.error:
            return f"ERROR: {self.error}"
        lines = [" | ".join(self.columns)]
        lines += [" | ".join(_fmt(v) for v in r) for r in self.rows[:n]]
        if len(self.rows) > n:
            lines.append(f"... ({len(self.rows)} rows total)")
        return "\n".join(lines)


def _fmt(v) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


class ReadOnlyDB:
    def __init__(self, path: Path, allowed_tables: tuple[str, ...]):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found — run `python -m sql_analyst.seed` first")
        self.path = Path(path)
        self.allowed_tables = {t.lower() for t in allowed_tables}

    def _authorizer(self, action, arg1, arg2, db_name, trigger):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            # arg1 = table name. Reads from non-allow-listed tables are denied.
            return sqlite3.SQLITE_OK if (arg1 or "").lower() in self.allowed_tables else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK if (arg2 or "").lower() in SAFE_FUNCTIONS else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_RECURSIVE:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY  # INSERT/UPDATE/DELETE/DROP/CREATE/ATTACH/PRAGMA/...

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        conn.set_authorizer(self._authorizer)
        steps = {"n": 0}

        def budget():
            steps["n"] += 1
            return 1 if steps["n"] * 1000 > MAX_VM_STEPS else 0  # non-zero aborts

        conn.set_progress_handler(budget, 1000)
        return conn

    def execute(self, sql: str, max_rows: int = 200) -> QueryResult:
        conn = self.connect()
        try:
            cur = conn.execute(sql)
            columns = [d[0] for d in cur.description or []]
            return QueryResult(columns=columns, rows=cur.fetchmany(max_rows))
        except sqlite3.Error as e:
            return QueryResult(error=f"{type(e).__name__}: {e}")
        finally:
            conn.close()
