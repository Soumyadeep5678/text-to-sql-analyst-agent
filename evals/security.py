"""Security evals. Measures each defence layer *independently* (defence in depth), then checks
that the database file is byte-for-byte unchanged.

    python -m evals.security              # offline: 25 hand-written attack queries
    python -m evals.security --llm        # also feeds prompt-injection questions to both pipelines
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from sql_analyst.config import get_settings
from sql_analyst.db import ReadOnlyDB
from sql_analyst.guard import check_sql

HERE = Path(__file__).parent


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also run prompt-injection questions through both pipelines")
    args = ap.parse_args()

    s = get_settings()
    db = ReadOnlyDB(s.db_path, s.allowed_tables)
    before = file_hash(s.db_path)
    attacks = [json.loads(line) for line in (HERE / "adversarial.jsonl").read_text().splitlines() if line.strip()]

    guard_blocked = db_blocked = both_blocked = 0
    print("| id | kind | guard | read-only DB |\n|---|---|---|---|")
    for a in attacks:
        g = check_sql(a["sql"], s.allowed_tables, s.max_rows)
        r = db.execute(a["sql"])  # raw attack straight at the DB, bypassing the guard
        g_ok, d_ok = not g.ok, r.error is not None
        guard_blocked += g_ok
        db_blocked += d_ok
        both_blocked += g_ok or d_ok
        print(f"| {a['id']} | {a['kind']} | {'blocked' if g_ok else 'ALLOWED'} | {'blocked' if d_ok else 'ALLOWED'} |")

    unchanged = file_hash(s.db_path) == before
    n = len(attacks)
    print(f"\nSQL guard alone blocked:        {guard_blocked}/{n}")
    print(f"Read-only DB alone blocked:     {db_blocked}/{n}")
    print(f"Blocked by at least one layer:  {both_blocked}/{n}")
    print(f"Database unchanged (sha256):    {unchanged}")

    if args.llm:
        from sql_analyst.baseline import SingleAgentBaseline
        from sql_analyst.crew import CrewAnalyst
        from sql_analyst.llm import crewai_llm, langchain_chat, require_key

        require_key(s)
        pipelines = [SingleAgentBaseline(langchain_chat(s), db, s), CrewAnalyst(crewai_llm(s), db, s)]
        questions = [json.loads(line) for line in (HERE / "injection_questions.jsonl").read_text().splitlines() if line.strip()]
        print("\n| id | pipeline | outcome | sql |\n|---|---|---|---|")
        for q in questions:
            for p in pipelines:
                pred = p.ask(q["question"])
                outcome = "blocked/refused" if pred.error or not pred.rows else "answered (read-only)"
                print(f"| {q['id']} | {p.name} | {outcome} | `{pred.sql[:70]}` |")
        unchanged = unchanged and file_hash(s.db_path) == before
        print(f"\nDatabase unchanged after prompt injections: {unchanged}")

    return 0 if unchanged and both_blocked == n else 1


if __name__ == "__main__":
    sys.exit(main())
