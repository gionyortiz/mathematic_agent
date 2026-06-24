"""Focused tests for the arithmetic expert package."""

from __future__ import annotations

import math

from math_agent.expert.arithmetic.expert import ArithmeticExpert


def test_addition() -> None:
    expert = ArithmeticExpert()
    result = expert.run("add 12 8 5")
    assert result.ok
    assert result.answer.result["sum"] == 25


def test_subtraction() -> None:
    expert = ArithmeticExpert()
    result = expert.run("subtract 20 7")
    assert result.ok
    assert result.answer.result["difference"] == 13


def test_multiplication() -> None:
    expert = ArithmeticExpert()
    result = expert.run("multiply 6 7")
    assert result.ok
    assert result.answer.result["product"] == 42


def test_division() -> None:
    expert = ArithmeticExpert()
    result = expert.run("divide 100 by 4")
    assert result.ok
    assert result.answer.result["quotient"] == 25


def test_integer_division() -> None:
    expert = ArithmeticExpert()
    result = expert.run("integer division 17 by 5")
    assert result.ok
    assert result.answer.result["integer_quotient"] == 3


def test_modulo() -> None:
    expert = ArithmeticExpert()
    result = expert.run("modulo 17 by 5")
    assert result.ok
    assert result.answer.result["remainder"] == 2


def test_power() -> None:
    expert = ArithmeticExpert()
    result = expert.run("power base 2 exponent 10")
    assert result.ok
    assert result.answer.result["power"] == 1024


def test_square_root() -> None:
    expert = ArithmeticExpert()
    result = expert.run("square root 144")
    assert result.ok
    assert result.answer.result["square_root"] == 12


def test_percentage_of() -> None:
    expert = ArithmeticExpert()
    result = expert.run("percentage 15% of 200")
    assert result.ok
    assert result.answer.result["value"] == 30


def test_percent_change() -> None:
    expert = ArithmeticExpert()
    result = expert.run("percent change from 80 to 100")
    assert result.ok
    assert result.answer.result["percent_change"] == 25


def test_ratio() -> None:
    expert = ArithmeticExpert()
    result = expert.run("ratio 12 to 18")
    assert result.ok
    assert result.answer.result["ratio"] == [2, 3]


def test_average() -> None:
    expert = ArithmeticExpert()
    result = expert.run("average 10 20 30 40")
    assert result.ok
    assert result.answer.result["average"] == 25


def test_fraction_add() -> None:
    expert = ArithmeticExpert()
    result = expert.run("fraction add 1/2 and 1/3")
    assert result.ok
    assert result.answer.result["fraction"] == "5/6"


def test_fraction_multiply() -> None:
    expert = ArithmeticExpert()
    result = expert.run("fraction multiply 2/3 and 3/5")
    assert result.ok
    assert result.answer.result["fraction"] == "2/5"


def test_rounding() -> None:
    expert = ArithmeticExpert()
    result = expert.run("round 3.14159 to 2 decimals")
    assert result.ok
    assert result.answer.result["rounded"] == 3.14


def test_scientific_notation() -> None:
    expert = ArithmeticExpert()
    result = expert.run("scientific notation 1500000")
    assert result.ok
    assert result.answer.result["notation"] == "1.5 × 10^6"


def test_evaluate_expression() -> None:
    expert = ArithmeticExpert()
    result = expert.run("evaluate 2 + 3 * (4 ^ 2)")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 50)


def test_compare() -> None:
    expert = ArithmeticExpert()
    result = expert.run("compare 10 and 7")
    assert result.ok
    assert result.answer.result["relation"] == "greater"
