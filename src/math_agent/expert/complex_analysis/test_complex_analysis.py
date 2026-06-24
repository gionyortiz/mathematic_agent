"""Focused tests for the complex analysis expert package."""

from __future__ import annotations

import math

from math_agent.expert.complex_analysis.expert import ComplexAnalysisExpert


def test_define_complex_analysis() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("define complex analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_modulus() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("modulus real 3 imag 4")
    assert result.ok
    assert math.isclose(result.answer.result["modulus"], 5.0)


def test_argument() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("argument real 1 imag 1")
    assert result.ok
    assert math.isclose(result.answer.result["argument"], math.pi / 4)


def test_polar_form() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("polar form real 3 imag 4")
    assert result.ok
    assert math.isclose(result.answer.result["r"], 5.0)


def test_conjugate() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("conjugate real 3 imag -4")
    assert result.ok
    assert result.answer.result["conjugate"] == {"real": 3.0, "imag": 4.0}


def test_complex_multiply() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("complex multiply z1 1 2 z2 3 4")
    assert result.ok
    assert result.answer.result["product"] == {"real": -5.0, "imag": 10.0}


def test_complex_divide() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("complex divide z1 1 2 z2 3 4")
    assert result.ok
    assert "quotient" in result.answer.result


def test_complex_power() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("complex power real 1 imag 1 n 3")
    assert result.ok
    assert result.answer.result["power"] == {"real": -2.0, "imag": 2.0}


def test_roots() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("roots real 1 imag 0 n 3")
    assert result.ok
    assert len(result.answer.result["roots"]) == 3


def test_cauchy_riemann() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("cauchy riemann u x^2-y^2 v 2*x*y")
    assert result.ok
    assert result.answer.result["satisfies_cauchy_riemann"] is True


def test_complex_derivative() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("complex derivative z^3")
    assert result.ok
    assert result.answer.result["derivative"] == "3*z**2"


def test_residue_simple_pole() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("residue function 1/(z-2) point 2")
    assert result.ok
    assert result.answer.result["residue"] == "1"


def test_residue_sin_over_z() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("residue function sin(z)/z point 0")
    assert result.ok
    assert result.answer.result["residue"] == "0"


def test_pole_order() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("pole order function 1/(z-2)^3 point 2")
    assert result.ok
    assert result.answer.result["pole_order"] == 3


def test_taylor_series() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("taylor series exp(z) around 0 order 4")
    assert result.ok
    assert "z**4" in result.answer.result["series"]


def test_cauchy_integral_basic() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("cauchy integral value function 1 point 0 radius 1")
    assert result.ok
    assert result.answer.result["integral_value"] == "2*I*pi"


def test_conformal_map_derivative() -> None:
    expert = ComplexAnalysisExpert()
    result = expert.run("conformal map derivative z^2 point 1")
    assert result.ok
    assert result.answer.result["locally_conformal"] is True
