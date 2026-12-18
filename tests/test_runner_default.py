"""Regression tests for the runner's JSON ``default`` handler (issue #14).

A float-like value must never be silently truncated to an int: the checker would
otherwise see a different solution from the one the program produced.
"""

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from cpsr._runner import _default
from cpsr.sandbox import run_program


def test_plain_json_values_are_unchanged():
    payload = {"i": 2, "f": 2.9, "s": "x", "b": True, "n": None, "l": [1, 2], "d": {"k": "v"}}
    assert json.dumps(payload, default=_default) == json.dumps(payload)


def test_decimal_fraction_becomes_float_not_truncated():
    assert _default(Decimal("2.9")) == 2.9
    assert isinstance(_default(Decimal("2.9")), float)
    assert json.loads(json.dumps({"x": Decimal("2.9")}, default=_default)) == {"x": 2.9}


def test_decimal_integer_like_becomes_int():
    assert _default(Decimal(3)) == 3
    assert isinstance(_default(Decimal(3)), int)
    assert _default(Decimal("3.0")) == 3


def test_fraction_and_numpy_numbers_do_not_truncate():
    assert _default(Fraction(3, 2)) == 1.5
    assert _default(Fraction(3, 1)) == 3.0
    np = pytest.importorskip("numpy")
    assert _default(np.int64(7)) == 7
    assert isinstance(_default(np.int64(7)), int)
    assert _default(np.float64(2.9)) == 2.9
    assert isinstance(_default(np.float64(2.9)), float)


def test_mixed_set_does_not_crash_at_sorted():
    result = _default({1, "x"})
    assert set(result) == {1, "x"}
    assert result == sorted(result, key=repr)  # deterministic order
    assert set(json.loads(json.dumps({"s": {1, "x"}}, default=_default))["s"]) == {1, "x"}


def test_unknown_type_gets_a_clear_marker():
    marker = _default(object())
    assert marker.startswith("<unserialisable ") and "object" in marker


def test_decimal_round_trips_through_the_runner():
    code = "from decimal import Decimal\ndef solve(i):\n    return {'x': Decimal('2.9')}\n"
    r = run_program(code, {}, timeout=30)
    assert r.status == "ok", r.error
    assert r.output == {"x": 2.9}
    assert isinstance(r.output["x"], float) and r.output["x"] != 2
