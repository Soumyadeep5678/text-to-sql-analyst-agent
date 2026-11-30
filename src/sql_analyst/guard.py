"""SQL guard — the first line of defence. Parses LLM-written SQL with sqlglot and only lets
through a single read-only SELECT over allow-listed tables, with a forced row LIMIT."""

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

logging.getLogger("sqlglot").setLevel(logging.ERROR)  # unparseable input is rejected below anyway

FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Merge,
    exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.TruncateTable, exp.Transaction,
    exp.Commit, exp.Rollback, exp.Into,
)
FORBIDDEN_FUNCTIONS = {"load_extension", "writefile", "readfile", "edit", "fts3_tokenizer", "sqlite_compileoption_get"}


@dataclass
class GuardResult:
    ok: bool
    sql: str
    reason: str = ""


def check_sql(sql: str, allowed_tables: tuple[str, ...], max_rows: int = 200) -> GuardResult:
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        return GuardResult(False, sql, "empty query")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        return GuardResult(False, sql, f"could not parse SQL: {str(e).splitlines()[0]}")
    if len(statements) != 1:
        return GuardResult(False, sql, f"exactly one statement allowed, got {len(statements)}")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return GuardResult(False, sql, f"only SELECT queries are allowed, got {tree.key.upper()}")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return GuardResult(False, sql, f"forbidden operation: {node.key.upper()}")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in FORBIDDEN_FUNCTIONS:
                return GuardResult(False, sql, f"forbidden function: {name}")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            return GuardResult(False, sql, f"schema-qualified table not allowed: {table.sql()}")
        if name not in allowed and name not in cte_names:
            return GuardResult(False, sql, f"table not allowed: {name}")

    if isinstance(tree, exp.Select) and tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    return GuardResult(True, tree.sql(dialect="sqlite"))
