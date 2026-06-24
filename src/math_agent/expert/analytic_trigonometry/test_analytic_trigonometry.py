"""Focused tests for the analytic trigonometry expert package."""

from __future__ import annotations

import math

from math_agent.expert.analytic_trigonometry.expert import AnalyticTrigonometryExpert


def test_degrees_to_radians() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("degrees to radians 180")
    assert result.ok
    assert math.isclose(result.answer.result["radians"], math.pi)


def test_radians_to_degrees() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("radians to degrees 3.1415926535")
    assert result.ok
    assert math.isclose(result.answer.result["degrees"], 180, rel_tol=1e-6)


def test_sin_degrees() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("sin degrees 30")
    assert result.ok
    assert math.isclose(result.answer.result["sin"], 0.5)


def test_cos_degrees() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("cos degrees 60")
    assert result.ok
    assert math.isclose(result.answer.result["cos"], 0.5)


def test_tan_degrees() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("tan degrees 45")
    assert result.ok
    assert math.isclose(result.answer.result["tan"], 1.0)


def test_unit_circle() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("unit circle angle 30")
    assert result.ok
    assert math.isclose(result.answer.result["sin"], 0.5)


def test_inverse_sin() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("inverse sin 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["degrees"], 30.0)


def test_pythagorean_identity() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("pythagorean identity sin 0.6 cos 0.8")
    assert result.ok
    assert result.answer.result["identity_holds"] is True


def test_law_of_cosines() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("law of cosines sides 3 4 angle 90")
    assert result.ok
    assert math.isclose(result.answer.result["opposite_side"], 5.0)


def test_law_of_sines() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("law of sines side 10 angle 30 target angle 45")
    assert result.ok
    expected = 10 * math.sin(math.radians(45)) / math.sin(math.radians(30))
    assert math.isclose(result.answer.result["target_side"], expected)


def test_triangle_area() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("triangle area sides 5 7 angle 30")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 8.75)


def test_right_triangle() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("right triangle opposite 3 adjacent 4")
    assert result.ok
    assert math.isclose(result.answer.result["hypotenuse"], 5.0)


def test_period_from_b() -> None:
    expert = AnalyticTrigonometryExpert()
    result = expert.run("period from b 4")
    assert result.ok
    assert math.isclose(result.answer.result["period"], math.pi / 2)
