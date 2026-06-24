"""Focused tests for the combinatorics expert package."""

from __future__ import annotations

from math_agent.expert.combinatorics.expert import CombinatoricsExpert


def test_define_combinatorics() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("define combinatorics")
    assert result.ok
    assert "definition" in result.answer.result


def test_factorial() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("factorial n 5")
    assert result.ok
    assert result.answer.result["factorial"] == 120


def test_permutation() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("permutation n 5 r 3")
    assert result.ok
    assert result.answer.result["permutations"] == 60


def test_combination() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("combination n 5 r 3")
    assert result.ok
    assert result.answer.result["combinations"] == 10


def test_arrangements_with_repetition() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("arrangements with repetition n 10 r 4")
    assert result.ok
    assert result.answer.result["arrangements"] == 10000


def test_combinations_with_repetition() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("combinations with repetition n 5 r 3")
    assert result.ok
    assert result.answer.result["combinations_with_repetition"] == 35


def test_binomial_coefficient() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("binomial coefficient n 10 k 4")
    assert result.ok
    assert result.answer.result["binomial_coefficient"] == 210


def test_multinomial() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("multinomial counts 2 3 1")
    assert result.ok
    assert result.answer.result["multinomial_coefficient"] == 60


def test_counting_rule() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("counting rule choices 3 4 5")
    assert result.ok
    assert result.answer.result["total_outcomes"] == 60


def test_inclusion_exclusion_two() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("inclusion exclusion two A 20 B 30 intersection 5")
    assert result.ok
    assert result.answer.result["union"] == 45


def test_inclusion_exclusion_three() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("inclusion exclusion three A 20 B 30 C 40 AB 5 AC 6 BC 7 ABC 2")
    assert result.ok
    assert result.answer.result["union"] == 74


def test_pigeonhole() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("pigeonhole items 10 boxes 3")
    assert result.ok
    assert result.answer.result["minimum_max_box"] == 4


def test_derangements() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("derangements n 5")
    assert result.ok
    assert result.answer.result["derangements"] == 44


def test_catalan() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("catalan n 4")
    assert result.ok
    assert result.answer.result["catalan"] == 14


def test_stirling_second() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("stirling second n 5 k 2")
    assert result.ok
    assert result.answer.result["stirling_second"] == 15


def test_integer_partitions() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("integer partitions n 5")
    assert result.ok
    assert result.answer.result["partitions"] == 7


def test_power_set_size() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("power set size n 6")
    assert result.ok
    assert result.answer.result["power_set_size"] == 64


def test_subsets_of_size() -> None:
    expert = CombinatoricsExpert()
    result = expert.run("subsets of size n 10 k 3")
    assert result.ok
    assert result.answer.result["subsets"] == 120
