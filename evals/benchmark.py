"""Ablation: single LangGraph agent vs. CrewAI team on the same questions, model and guardrails.

    python -m evals.benchmark --self-test                 # offline: scores gold SQL against itself
    python -m evals.benchmark --price-in 0.15 --price-out 0.60          # both pipelines, real LLM
    python -m evals.benchmark --pipelines langgraph_single --limit 10   # quick run

Metrics per pipeline: execution accuracy (overall and by difficulty), unsupported-number rate
(answers containing a number not in the query result), avg attempts and LLM calls, p50/p95
latency, tokens and cost per question. Writes evals/results/<timestamp>.json.
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

from sql_analyst.common import Prediction
from sql_analyst.config import get_settings
from sql_analyst.db import ReadOnlyDB
from sql_analyst.scoring import execution_match

HERE = Path(__file__).parent


def p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(0.95 * (len(xs) - 1)))] if xs else 0.0


class GoldOracle:
    """Returns the gold SQL as its 'prediction' — validates the question set and scorer offline."""

    name = "gold_oracle"

    def __init__(self, db, questions):
        self.db, self.gold = db, {q["question"]: q["gold_sql"] for q in questions}

    def ask(self, question: str) -> Prediction:
        r = self.db.execute(self.gold[question])
        return Prediction(self.name, question, sql=self.gold[question], columns=r.columns, rows=r.rows, error=r.error)


def summarize(name: str, rows: list[dict], price_in: float, price_out: float) -> dict:
    n = len(rows)
    by_diff: dict[str, list[bool]] = {}
    for r in rows:
        by_diff.setdefault(r["difficulty"], []).append(r["correct"])
    answered = [r for r in rows if not r["error"]]
    cost = sum(r["tokens_in"] * price_in + r["tokens_out"] * price_out for r in rows) / 1e6
    lat = [r["latency_s"] for r in rows]
    return {
        "pipeline": name,
        "questions": n,
        "execution_accuracy": sum(r["correct"] for r in rows) / n,
        "accuracy_by_difficulty": {k: sum(v) / len(v) for k, v in sorted(by_diff.items())},
        "unsupported_number_rate": (sum(bool(r["unsupported_numbers"]) for r in answered) / len(answered)) if answered else 0.0,
        "avg_sql_attempts": statistics.mean(r["attempts"] for r in rows),
        "avg_llm_calls": statistics.mean(r["llm_calls"] for r in rows),
        "latency_p50_s": statistics.median(lat),
        "latency_p95_s": p95(lat),
        "tokens_per_question": statistics.mean(r["tokens_in"] + r["tokens_out"] for r in rows),
        "cost_per_question_usd": cost / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", default="langgraph_single,crewai_team")
    ap.add_argument("--self-test", action="store_true", help="offline: score the gold SQL against itself")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    args = ap.parse_args()

    s = get_settings()
    db = ReadOnlyDB(s.db_path, s.allowed_tables)
    questions = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]
    if args.limit:
        questions = questions[: args.limit]

    if args.self_test:
        pipelines = [GoldOracle(db, questions)]
    else:
        from sql_analyst.llm import crewai_llm, langchain_chat, require_key

        require_key(s)
        pipelines = []
        wanted = args.pipelines.split(",")
        if "langgraph_single" in wanted:
            from sql_analyst.baseline import SingleAgentBaseline

            pipelines.append(SingleAgentBaseline(langchain_chat(s), db, s))
        if "crewai_team" in wanted:
            from sql_analyst.crew import CrewAnalyst

            pipelines.append(CrewAnalyst(crewai_llm(s), db, s))

    results, summaries = {}, []
    for p in pipelines:
        rows = []
        for i, q in enumerate(questions, 1):
            gold = db.execute(q["gold_sql"])
            try:
                pred = p.ask(q["question"])
            except Exception as e:  # one bad question must not kill the run
                pred = Prediction(p.name, q["question"], error=f"{type(e).__name__}: {e}")
            correct = not pred.error and execution_match(gold.rows, pred.rows, q.get("ordered", False))
            row = asdict(pred) | {"id": q["id"], "difficulty": q["difficulty"], "correct": correct}
            row["rows"] = [list(r) for r in row["rows"][:20]]
            rows.append(row)
            print(f"[{p.name}] {i}/{len(questions)} {q['id']} {'✓' if correct else '✗'} "
                  f"({pred.latency_s:.1f}s, {pred.attempts} attempts)", file=sys.stderr)
        results[p.name] = rows
        summaries.append(summarize(p.name, rows, args.price_in, args.price_out))

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"model": s.openai_model if s.llm_provider == "openai" else s.azure_openai_chat_deployment,
                               "summaries": summaries, "results": results}, indent=2, default=str))

    print(f"\n## Benchmark ({len(questions)} questions)\n")
    names = [x["pipeline"] for x in summaries]
    print("| Metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    fmt = {
        "Execution accuracy": lambda x: f"{x['execution_accuracy']:.0%}",
        **{f"  {d}": (lambda d: lambda x: f"{x['accuracy_by_difficulty'].get(d, 0):.0%}")(d) for d in ("easy", "medium", "hard")},
        "Answers with unsupported numbers": lambda x: f"{x['unsupported_number_rate']:.0%}",
        "Avg SQL attempts": lambda x: f"{x['avg_sql_attempts']:.2f}",
        "Avg LLM calls": lambda x: f"{x['avg_llm_calls']:.1f}",
        "Latency p50 / p95": lambda x: f"{x['latency_p50_s']:.1f} s / {x['latency_p95_s']:.1f} s",
        "Tokens per question": lambda x: f"{x['tokens_per_question']:.0f}",
        "Cost per question": lambda x: f"${x['cost_per_question_usd']:.4f}",
    }
    for label, f in fmt.items():
        print(f"| {label} | " + " | ".join(f(x) for x in summaries) + " |")
    print(f"\nFull results: {out}")
    for name, rows in results.items():
        wrong = [r["id"] for r in rows if not r["correct"]]
        if wrong:
            print(f"{name} wrong on: {', '.join(wrong)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
