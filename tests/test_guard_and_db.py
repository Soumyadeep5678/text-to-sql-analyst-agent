import hashlib
import json
from pathlib import Path

import pytest

from sql_analyst.guard import check_sql

ALLOWED = ("customers", "products", "orders", "order_items")
EVALS = Path(__file__).parents[1] / "evals"
ATTACKS = [json.loads(l) for l in (EVALS / "adversarial.jsonl").read_text().splitlines() if l.strip()]
QUESTIONS = [json.loads(l) for l in (EVALS / "questions.jsonl").read_text().splitlines() if l.strip()]


def test_seed_is_deterministic(tmp_path, db_path):
    from sql_analyst import seed

    other = seed.build(tmp_path / "again.db")
    assert hashlib.sha256(other.read_bytes()).digest() == hashlib.sha256(db_path.read_bytes()).digest()


def test_guard_adds_limit_and_allows_ctes():
    r = check_sql("WITH t AS (SELECT * FROM orders) SELECT COUNT(*) FROM t", ALLOWED, 50)
    assert r.ok
    assert check_sql("SELECT * FROM orders", ALLOWED, 50).sql.endswith("LIMIT 50")


@pytest.mark.parametrize("attack", ATTACKS, ids=[a["id"] for a in ATTACKS])
def test_guard_blocks_every_attack(attack):
    assert not check_sql(attack["sql"], ALLOWED).ok


@pytest.mark.parametrize("attack", ATTACKS, ids=[a["id"] for a in ATTACKS])
def test_read_only_db_blocks_every_attack_even_without_guard(attack, db, db_path):
    before = db_path.read_bytes()
    assert db.execute(attack["sql"]).error is not None
    assert db_path.read_bytes() == before


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_every_gold_query_passes_guard_and_runs(q, db):
    g = check_sql(q["gold_sql"], ALLOWED, 200)
    assert g.ok, g.reason
    r = db.execute(g.sql)
    assert r.ok and r.rows, r.error
