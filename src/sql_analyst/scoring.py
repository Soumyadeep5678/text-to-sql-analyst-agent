"""Execution accuracy: does the predicted SQL return the same data as the gold SQL?

Rules (close to the BIRD / Spider "execution match" convention, slightly lenient on columns):
- Floats are rounded to 2 decimals before comparing.
- Row order matters only when the question is marked `ordered`.
- Extra columns in the prediction are allowed if some subset of its columns matches gold exactly
  (e.g. returning name *and* id when only name was asked for).
"""

from collections import Counter
from itertools import permutations


def _norm(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, int) and not isinstance(v, bool):
        return round(float(v), 2)
    return v


def _rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(_norm(v) for v in r) for r in rows]


def _same(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    return gold == pred if ordered else Counter(gold) == Counter(pred)


def execution_match(gold_rows: list[tuple], pred_rows: list[tuple], ordered: bool = False) -> bool:
    gold, pred = _rows(gold_rows), _rows(pred_rows)
    if len(gold) != len(pred):
        return False
    if _same(gold, pred, ordered):
        return True
    if not gold:
        return True
    g_cols, p_cols = len(gold[0]), len(pred[0]) if pred else 0
    if p_cols < g_cols or p_cols > 7:
        return False
    for combo in permutations(range(p_cols), g_cols):
        projected = [tuple(r[i] for i in combo) for r in pred]
        if _same(gold, projected, ordered):
            return True
    return False
