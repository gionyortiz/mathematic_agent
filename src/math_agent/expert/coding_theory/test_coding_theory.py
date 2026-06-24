"""Focused tests for the coding_theory expert package."""

from __future__ import annotations

import math

from math_agent.expert.coding_theory.expert import CodingTheoryExpert


def test_define_coding_theory() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("define coding theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_hamming_distance() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("hamming distance 101101 and 100001")
    assert result.ok
    assert result.answer.result["hamming_distance"] == 2


def test_hamming_weight() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("hamming weight 101101")
    assert result.ok
    assert result.answer.result["hamming_weight"] == 4


def test_code_rate() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("code rate k 4 n 7")
    assert result.ok
    assert math.isclose(result.answer.result["rate"], 4 / 7)


def test_minimum_distance() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("minimum distance codewords 000 111 101")
    assert result.ok
    assert result.answer.result["minimum_distance"] == 1


def test_detect_correct_capacity() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("detect correct from distance 3")
    assert result.ok
    assert result.answer.result["detectable_errors"] == 2
    assert result.answer.result["correctable_errors"] == 1


def test_even_parity_encode() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("even parity encode 1011")
    assert result.ok
    assert result.answer.result["encoded"] == "10111"


def test_even_parity_check() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("even parity check 10111")
    assert result.ok
    assert result.answer.result["valid_even_parity"] is True


def test_repetition_encode() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("repetition encode bit 1 n 5")
    assert result.ok
    assert result.answer.result["encoded"] == "11111"


def test_majority_decode() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("majority decode 11101")
    assert result.ok
    assert result.answer.result["decoded"] == 1


def test_linear_encode() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("linear encode message 101 generator 1 0 1;0 1 1;1 1 0")
    assert result.ok
    assert result.answer.result["encoded"] == "011"


def test_syndrome() -> None:
    expert = CodingTheoryExpert()
    result = expert.run(
        "syndrome word 1011011 parity check 1 0 1 1 0 0 0;0 1 1 0 1 0 0;1 1 0 0 0 1 0"
    )
    assert result.ok
    assert "syndrome" in result.answer.result


def test_hamming74_encode() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("hamming74 encode 1011")
    assert result.ok
    assert len(result.answer.result["encoded"]) == 7


def test_hamming74_syndrome() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("hamming74 syndrome 1011011")
    assert result.ok
    assert len(result.answer.result["syndrome"]) == 3


def test_hamming74_correct() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("hamming74 correct 1011011")
    assert result.ok
    assert len(result.answer.result["corrected"]) == 7


def test_binary_symmetric_capacity() -> None:
    expert = CodingTheoryExpert()
    result = expert.run("binary symmetric capacity p 0.1")
    assert result.ok
    expected = 1 + 0.1 * math.log2(0.1) + 0.9 * math.log2(0.9)
    assert math.isclose(result.answer.result["capacity"], expected)
