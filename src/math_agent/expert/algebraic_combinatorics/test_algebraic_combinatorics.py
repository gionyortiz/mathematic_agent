"""Focused tests for the algebraic combinatorics expert package."""

from __future__ import annotations

from math_agent.expert.algebraic_combinatorics.expert import AlgebraicCombinatoricsExpert


def test_factorial() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("factorial 6")
    assert result.ok
    assert result.answer.result["value"] == 720


def test_permutations() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("permutations n 5 r 3")
    assert result.ok
    assert result.answer.result["value"] == 60


def test_binomial() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("binomial coefficient n 8 k 3")
    assert result.ok
    assert result.answer.result["value"] == 56


def test_pascal_identity() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("pascal identity n 6 k 2")
    assert result.ok
    assert result.answer.result["left"] == result.answer.result["right"]


def test_vandermonde() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("vandermonde r 2 s 3 n 4")
    assert result.ok
    assert result.answer.result["left"] == result.answer.result["right"]


def test_integer_partitions() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("integer partitions of 5")
    assert result.ok
    assert result.answer.result["count"] == 7


def test_integer_compositions() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("integer compositions of 5")
    assert result.ok
    assert result.answer.result["count"] == 16


def test_fibonacci_recurrence() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("fibonacci recurrence n 8")
    assert result.ok
    assert result.answer.result["value"] == 21


def test_chromatic_complete_graph() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("chromatic polynomial complete graph 4")
    assert result.ok
    assert result.answer.result["chromatic_polynomial"] == "x-0 * x-1 * x-2 * x-3"


def test_hook_length_tableaux() -> None:
    expert = AlgebraicCombinatoricsExpert()
    result = expert.run("young tableaux hook length shape 3 2")
    assert result.ok
    assert result.answer.result["count"] == 5
