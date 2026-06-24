"""Tests for the Enumerative Combinatorics expert."""

from __future__ import annotations

import pytest

from math_agent.expert import EnumerativeCombinatoricsExpert


@pytest.fixture()
def expert() -> EnumerativeCombinatoricsExpert:
    return EnumerativeCombinatoricsExpert()


def test_define_enumerative_combinatorics(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("define enumerative combinatorics")
    assert result.ok
    assert "definition" in result.answer.result


def test_factorial(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("factorial n 5")
    assert result.ok
    assert result.answer.result["value"] == 120


def test_permutation(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("permutation n 5 r 2")
    assert result.ok
    assert result.answer.result["value"] == 20


def test_combination(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("combination n 5 r 2")
    assert result.ok
    assert result.answer.result["value"] == 10


def test_combination_repetition(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("combination repetition n 4 r 3")
    assert result.ok
    assert result.answer.result["value"] == 20


def test_circular_permutation(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("circular permutation n 5")
    assert result.ok
    assert result.answer.result["value"] == 24


def test_multinomial(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("multinomial counts 2 3 1")
    assert result.ok
    assert result.answer.result["value"] == 60


def test_composition_count(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("composition count n 7 k 3")
    assert result.ok
    assert result.answer.result["value"] == 15


def test_weak_composition_count(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("weak composition count n 7 k 3")
    assert result.ok
    assert result.answer.result["value"] == 36


def test_partition_number(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("partition number n 6")
    assert result.ok
    assert result.answer.result["value"] == 11


def test_derangement(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("derangement n 5")
    assert result.ok
    assert result.answer.result["value"] == 44


def test_inclusion_exclusion_two(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("inclusion exclusion two a 10 b 8 intersection 3")
    assert result.ok
    assert result.answer.result["value"] == 15


def test_inclusion_exclusion_three(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("inclusion exclusion three a 10 b 8 c 7 ab 3 ac 2 bc 1 abc 1")
    assert result.ok
    assert result.answer.result["value"] == 20


def test_stirling_second(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("stirling second n 5 k 2")
    assert result.ok
    assert result.answer.result["value"] == 15


def test_bell_number(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("bell number n 5")
    assert result.ok
    assert result.answer.result["value"] == 52


def test_catalan_number(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("catalan n 4")
    assert result.ok
    assert result.answer.result["value"] == 14


def test_pascal_entry(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("pascal n 5 k 2")
    assert result.ok
    assert result.answer.result["value"] == 10


def test_binomial_coefficient(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("binomial coefficient n 6 k 3")
    assert result.ok
    assert result.answer.result["value"] == 20


def test_binomial_theorem_coefficient(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("binomial theorem coefficient n 5 k 2")
    assert result.ok
    assert result.answer.result["value"] == 10


def test_generating_coefficient_geometric(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("generating coefficient geometric n 4")
    assert result.ok
    assert result.answer.result["value"] == 1


def test_generating_coefficient_power(expert: EnumerativeCombinatoricsExpert) -> None:
    result = expert.run("generating coefficient one_over_one_minus_x_power k 3 n 5")
    assert result.ok
    assert result.answer.result["value"] == 21