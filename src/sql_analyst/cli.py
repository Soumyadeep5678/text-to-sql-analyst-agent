"""Ask a question from the terminal.

    sql-analyst "Which city generated the most revenue?"
    sql-analyst --pipeline langgraph_single "What was total revenue in 2025?"
    sql-analyst --pipeline both "Show revenue by category"
"""

import argparse

from sql_analyst.config import get_settings
from sql_analyst.db import QueryResult, ReadOnlyDB
from sql_analyst.llm import require_key


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the retail database a question in plain English.")
    ap.add_argument("question")
    ap.add_argument("--pipeline", choices=["crewai_team", "langgraph_single", "both"], default="crewai_team")
    args = ap.parse_args()

    s = get_settings()
    require_key(s)
    if not s.db_path.exists():
        from sql_analyst import seed

        seed.build(s.db_path)
    db = ReadOnlyDB(s.db_path, s.allowed_tables)

    pipelines = []
    if args.pipeline in ("langgraph_single", "both"):
        from sql_analyst.baseline import SingleAgentBaseline
        from sql_analyst.llm import langchain_chat

        pipelines.append(SingleAgentBaseline(langchain_chat(s), db, s))
    if args.pipeline in ("crewai_team", "both"):
        from sql_analyst.crew import CrewAnalyst
        from sql_analyst.llm import crewai_llm

        pipelines.append(CrewAnalyst(crewai_llm(s), db, s))

    for p in pipelines:
        pred = p.ask(args.question)
        print(f"\n=== {p.name} ({pred.latency_s:.1f}s, {pred.attempts} SQL attempts, {pred.llm_calls} LLM calls) ===")
        print(f"SQL:\n{pred.sql}\n")
        print(QueryResult(pred.columns, pred.rows, pred.error).preview(10))
        print(f"\nAnswer: {pred.answer}")
        if pred.unsupported_numbers:
            print(f"⚠ numbers not found in the result: {pred.unsupported_numbers}")
        print(f"Trace: {' → '.join(pred.trace)}")


if __name__ == "__main__":
    main()
