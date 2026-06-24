"""Tests for FiniteDifferenceMethodsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FiniteDifferenceMethodsExpert


@pytest.fixture()
def expert() -> FiniteDifferenceMethodsExpert:
    return FiniteDifferenceMethodsExpert()


def test_define_finite_difference_methods(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("define finite difference methods")
    assert result.ok
    assert "definition" in result.answer.result


def test_forward_difference(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("forward difference values 0 1 4 h 1")
    assert result.ok
    assert math.isclose(result.answer.result["derivative"], 1.0)


def test_backward_difference(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("backward difference values 0 1 4 h 1")
    assert result.ok
    assert math.isclose(result.answer.result["derivative"], 3.0)


def test_central_difference(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("central difference values 0 1 4 h 1")
    assert result.ok
    assert math.isclose(result.answer.result["derivative"], 2.0)


def test_second_derivative_central(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("second derivative central values 0 1 4 h 1")
    assert result.ok
    assert math.isclose(result.answer.result["second_derivative"], 2.0)


def test_explicit_heat_stability(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("explicit heat stability alpha 1 dt 0.1 dx 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["r"], 0.4)
    assert result.answer.result["stable"] is True


def test_poisson_1d_matrix(expert: FiniteDifferenceMethodsExpert) -> None:
    result = expert.run("poisson 1d matrix points 4 h 0.5")
    assert result.ok
    expected = [
        [8.0, -4.0, 0.0, 0.0],
        [-4.0, 8.0, -4.0, 0.0],
        [0.0, -4.0, 8.0, -4.0],
        [0.0, 0.0, -4.0, 8.0],
    ]
    assert result.answer.result["matrix"] == expected