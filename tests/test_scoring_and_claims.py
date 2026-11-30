from sql_analyst.claims import unsupported_numbers
from sql_analyst.scoring import execution_match


def test_order_insensitive_by_default():
    assert execution_match([("a", 1), ("b", 2)], [("b", 2), ("a", 1)])
    assert not execution_match([("a", 1), ("b", 2)], [("b", 2), ("a", 1)], ordered=True)


def test_float_rounding_and_int_float_equivalence():
    assert execution_match([(83561266.67,)], [(83561266.6712,)])
    assert execution_match([(400,)], [(400.0,)])


def test_extra_columns_allowed_but_missing_columns_not():
    gold = [("Kolkata",)]
    assert execution_match(gold, [(11, "Kolkata", 9_999_999.0)])
    assert not execution_match([("Kolkata", 1.0)], [("Kolkata",)])


def test_row_count_must_match():
    assert not execution_match([("a",)], [("a",), ("b",)])


def test_claims_supported_by_result():
    rows = [("Electronics", 69867583.35), ("Home", 6858299.56)]
    assert unsupported_numbers("Electronics earned INR 69,867,583.35, Home INR 6,858,299.56.", rows) == []


def test_claims_flags_invented_numbers():
    rows = [("Electronics", 69867583.35), ("Home", 6858299.56)]
    bad = unsupported_numbers("Electronics earned 10.2 times more than Home (INR 63,009,283.79 more).", rows)
    assert 10.2 in bad and 63009283.79 in bad


def test_numbers_from_question_and_rounding_are_allowed():
    rows = [(12.19,)]
    assert unsupported_numbers("Revenue grew 12.2% from October 2025 to November 2025.", rows,
                               "By what percentage did revenue change from October 2025 to November 2025?") == []
