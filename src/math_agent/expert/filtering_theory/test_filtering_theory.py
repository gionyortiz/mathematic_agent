"""Tests for FilteringTheoryExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FilteringTheoryExpert


@pytest.fixture()
def expert() -> FilteringTheoryExpert:
    return FilteringTheoryExpert()


def test_define_filtering_theory(expert: FilteringTheoryExpert) -> None:
    result = expert.run("define filtering theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_bayes_binary_update(expert: FilteringTheoryExpert) -> None:
    result = expert.run("bayes binary update prior 0.6 likelihood1 0.8 likelihood0 0.3")
    assert result.ok
    expected = (0.8 * 0.6) / (0.8 * 0.6 + 0.3 * 0.4)
    assert math.isclose(result.answer.result["posterior"], expected)


def test_kalman_scalar_predict(expert: FilteringTheoryExpert) -> None:
    result = expert.run("kalman scalar predict x 2 p 1 a 1 q 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["x_pred"], 2.0)
    assert math.isclose(result.answer.result["p_pred"], 1.5)


def test_kalman_scalar_update(expert: FilteringTheoryExpert) -> None:
    result = expert.run("kalman scalar update x_pred 2 p_pred 1.5 z 2.2 h 1 r 0.25")
    assert result.ok
    assert "x_post" in result.answer.result
    assert "p_post" in result.answer.result


def test_innovation(expert: FilteringTheoryExpert) -> None:
    result = expert.run("innovation z 2.2 h 1 x_pred 2")
    assert result.ok
    assert math.isclose(result.answer.result["innovation"], 0.2)


def test_moving_average(expert: FilteringTheoryExpert) -> None:
    result = expert.run("moving average sequence 1 2 3 4 5 window 3")
    assert result.ok
    assert result.answer.result["smoothed"] == [2.0, 3.0, 4.0]


def test_exponential_smoothing_step(expert: FilteringTheoryExpert) -> None:
    result = expert.run("exponential smoothing step alpha 0.2 observation 10 previous 8")
    assert result.ok
    assert math.isclose(result.answer.result["smoothed"], 8.4)


def test_steady_state_scalar_gain(expert: FilteringTheoryExpert) -> None:
    result = expert.run("steady state scalar gain p_pred 1.5 h 1 r 0.25")
    assert result.ok
    expected = 1.5 / (1.5 + 0.25)
    assert math.isclose(result.answer.result["gain"], expected)