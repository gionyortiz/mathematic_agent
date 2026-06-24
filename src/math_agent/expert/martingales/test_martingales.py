"""Tests for Martingales expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.martingales.expert import MartingalesExpert


@pytest.fixture
def expert() -> MartingalesExpert:
    return MartingalesExpert()


def test_definition(expert: MartingalesExpert) -> None:
    result = expert.run("define martingales")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_conditional_expectation_two_outcomes(expert: MartingalesExpert) -> None:
    result = expert.run("conditional expectation two outcomes p 0.4 x_up 2 x_down -1")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_next"] == pytest.approx(0.4 * 2 + 0.6 * (-1))


def test_martingale_step_check_true(expert: MartingalesExpert) -> None:
    result = expert.run("martingale step check current 0 p 0.5 x_up 1 x_down -1")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_martingale_step"] is True


def test_martingale_step_check_false(expert: MartingalesExpert) -> None:
    result = expert.run("martingale step check current 1 p 0.5 x_up 1 x_down -1")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_martingale_step"] is False


def test_fair_game_expected_total(expert: MartingalesExpert) -> None:
    result = expert.run("fair game expected total n 10 p 0.5 win 1 loss 1")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_total"] == pytest.approx(0.0)


def test_doob_maximal_inequality_bound(expert: MartingalesExpert) -> None:
    result = expert.run("doob maximal inequality bound exn 2 a 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["probability_upper_bound"] == pytest.approx(0.4)


def test_azuma_hoeffding_bound(expert: MartingalesExpert) -> None:
    result = expert.run("azuma hoeffding bound t 2 c 1 n 10")
    assert result.ok
    assert result.verified
    expected = 2.0 * math.exp(-(4.0) / (20.0))
    assert result.answer.result["tail_bound"] == pytest.approx(expected)


def test_optional_stopping_expectation(expert: MartingalesExpert) -> None:
    result = expert.run("optional stopping expectation x0 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_stopped_value"] == pytest.approx(3.0)


def test_quadratic_variation_symmetric_rw(expert: MartingalesExpert) -> None:
    result = expert.run("quadratic variation symmetric rw n 12")
    assert result.ok
    assert result.verified
    assert result.answer.result["quadratic_variation"] == pytest.approx(12.0)


def test_predictable_increment_mean(expert: MartingalesExpert) -> None:
    result = expert.run("predictable increment mean p 0.5 up 1 down -1")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_increment"] == pytest.approx(0.0)


def test_invalid_probability(expert: MartingalesExpert) -> None:
    result = expert.run("conditional expectation two outcomes p 1.2 x_up 2 x_down -1")
    assert not result.ok
    assert result.error is not None


def test_invalid_doob_a(expert: MartingalesExpert) -> None:
    result = expert.run("doob maximal inequality bound exn 2 a 0")
    assert not result.ok
    assert result.error is not None
