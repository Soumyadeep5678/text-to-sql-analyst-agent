"""Deterministic claim checker: every number in the written answer must trace back to the
query result. Used by the CrewAI critic step and as an eval metric for both pipelines."""

import re

NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for m in NUMBER_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _supported(n: float, values: list[float]) -> bool:
    for v in values:
        if v == n or (v and abs(v - n) / abs(v) <= 0.005):  # 0.5% for rounding ("1.2 lakh"-style)
            return True
        if abs(round(v) - n) < 1e-9 or abs(round(v, 1) - n) < 1e-9:
            return True
    return False


def unsupported_numbers(answer: str, rows: list[tuple], question: str = "") -> list[float]:
    """Numbers in `answer` that appear neither in the result rows nor in the question."""
    values: list[float] = []
    for row in rows:
        for cell in row:
            if isinstance(cell, (int, float)) and not isinstance(cell, bool):
                values.append(float(cell))
            elif isinstance(cell, str):
                values.extend(_numbers(cell))  # e.g. '2025-11' → 2025, 11
    values.append(float(len(rows)))  # "there are 12 cities" is supported by the row count
    allowed_from_question = set(_numbers(question))
    bad = []
    for n in _numbers(answer):
        if n in allowed_from_question or (n.is_integer() and 0 <= n <= 10 and n not in values and len(rows) <= 10):
            continue  # list ordinals like "1." "2." in a top-5 answer
        if not _supported(n, values):
            bad.append(n)
    return bad
