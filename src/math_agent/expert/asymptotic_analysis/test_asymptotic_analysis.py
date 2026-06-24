"""Focused tests for the asymptotic analysis expert package."""

from __future__ import annotations

import math

from math_agent.expert.asymptotic_analysis.expert import AsymptoticAnalysisExpert


def test_define_big_o() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("define big o")
    assert result.ok
    assert "definition" in result.answer.result


def test_dominant_term() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("dominant term 3*n^3 + 2*n^2 + 7")
    assert result.ok
    assert "n**3" in result.answer.result["dominant_term"]


def test_big_o_polynomial() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("big o of 3*n^3 + 2*n^2 + 7")
    assert result.ok
    assert "O(" in result.answer.result["big_o"]


def test_limit_ratio_zero() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("limit ratio n^2 over n^3")
    assert result.ok
    assert result.answer.result["limit_ratio"] == "0"


def test_asymptotic_equivalent() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("asymptotic equivalent n^2 + 3*n over n^2")
    assert result.ok
    assert result.answer.result["asymptotically_equivalent"] is True


def test_little_o() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("little o check n over n^2")
    assert result.ok
    assert result.answer.result["is_little_o"] is True


def test_theta_check() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("theta check 5*n^2 + 7*n against n^2")
    assert result.ok
    assert result.answer.result["is_theta"] is True


def test_complexity_classify() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("complexity classify n log n")
    assert result.ok
    assert "linearithmic" in result.answer.result["classification"]


def test_master_theorem_case_2() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("master theorem a 2 b 2 d 1")
    assert result.ok
    assert result.answer.result["case"] == "case 2"


def test_master_theorem_case_3() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("master theorem a 2 b 2 d 2")
    assert result.ok
    assert result.answer.result["case"] == "case 3"


def test_stirling() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("stirling n 10")
    assert result.ok
    expected = math.sqrt(2 * math.pi * 10) * (10 / math.e) ** 10
    assert math.isclose(result.answer.result["stirling_approximation"], expected)


def test_harmonic() -> None:
    expert = AsymptoticAnalysisExpert()
    result = expert.run("harmonic approximation n 1000")
    assert result.ok
    assert result.answer.result["harmonic_approximation"] > 0
