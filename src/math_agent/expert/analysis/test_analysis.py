"""Focused tests for the analysis expert package."""

from __future__ import annotations

from math_agent.expert.analysis.expert import AnalysisExpert


def test_define_real_analysis() -> None:
    expert = AnalysisExpert()
    result = expert.run("define real analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_limit_sin_over_x() -> None:
    expert = AnalysisExpert()
    result = expert.run("limit sin(x)/x as x to 0")
    assert result.ok
    assert result.answer.result["limit"] == "1"


def test_limit_at_infinity() -> None:
    expert = AnalysisExpert()
    result = expert.run("limit 1/x as x to infinity")
    assert result.ok
    assert result.answer.result["limit"] == "0"


def test_continuity_polynomial() -> None:
    expert = AnalysisExpert()
    result = expert.run("check continuity x^2 at x 2")
    assert result.ok
    assert result.answer.result["continuous"] is True


def test_sequence_limit() -> None:
    expert = AnalysisExpert()
    result = expert.run("sequence convergence formula 1/n")
    assert result.ok
    assert result.answer.result["limit"] == "0"


def test_geometric_series_converges() -> None:
    expert = AnalysisExpert()
    result = expert.run("geometric series ratio 0.5")
    assert result.ok
    assert result.answer.result["converges"] is True


def test_geometric_series_diverges() -> None:
    expert = AnalysisExpert()
    result = expert.run("geometric series ratio 2")
    assert result.ok
    assert result.answer.result["converges"] is False


def test_p_series_converges() -> None:
    expert = AnalysisExpert()
    result = expert.run("p series p 2")
    assert result.ok
    assert result.answer.result["converges"] is True


def test_p_series_diverges() -> None:
    expert = AnalysisExpert()
    result = expert.run("p series p 0.5")
    assert result.ok
    assert result.answer.result["converges"] is False


def test_supremum() -> None:
    expert = AnalysisExpert()
    result = expert.run("supremum of 1 2 3 4")
    assert result.ok
    assert result.answer.result["supremum"] == 4


def test_infimum() -> None:
    expert = AnalysisExpert()
    result = expert.run("infimum of 1 2 3 4")
    assert result.ok
    assert result.answer.result["infimum"] == 1
