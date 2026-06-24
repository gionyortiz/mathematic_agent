"""Tests for the Ergodic Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ErgodicTheoryExpert


@pytest.fixture()
def expert() -> ErgodicTheoryExpert:
    return ErgodicTheoryExpert()


def test_define_ergodic_theory(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("define ergodic theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_measure_preserving(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("define measure preserving")
    assert result.ok
    assert "definition" in result.answer.result


def test_time_average(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("time average values 1 2 3 4")
    assert result.ok
    assert result.answer.result["average"] == 2.5


def test_space_average(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("space average values 1 2 3 4 weights 0.1 0.2 0.3 0.4")
    assert result.ok
    assert math.isclose(result.answer.result["average"], 3.0)


def test_birkhoff_average_map(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("birkhoff average map expression 2*x mod 1 observable x x0 0.123 steps 10")
    assert result.ok
    assert "average" in result.answer.result
    assert len(result.answer.result["orbit"]) == 11


def test_orbit_mod_map(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("orbit mod map expression 2*x mod 1 x0 0.2 steps 5")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 6


def test_circle_rotation_orbit(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("circle rotation orbit alpha 0.25 x0 0.1 steps 5")
    assert result.ok
    assert result.answer.result["orbit"] == [0.1, 0.35, 0.6, 0.85, 0.10000000000000009, 0.3500000000000001]


def test_circle_rotation_classify_rational(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("circle rotation classify alpha 0.25")
    assert result.ok
    assert result.answer.result["rational_alpha_detected"] is True


def test_finite_invariant_check(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("finite invariant check matrix 0.8 0.2;0.3 0.7 distribution 0.6 0.4")
    assert result.ok
    assert result.answer.result["invariant"] is True


def test_stationary_two_state(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("stationary two state p01 0.2 p10 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["stationary"][0], 0.6)
    assert math.isclose(result.answer.result["stationary"][1], 0.4)


def test_markov_ergodic_two_state(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("markov ergodic two state p01 0.2 p10 0.3")
    assert result.ok
    assert result.answer.result["ergodic"] is True


def test_markov_mixing_two_state(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("markov mixing two state p00 0.8 p01 0.2 p10 0.3 p11 0.7")
    assert result.ok
    assert result.answer.result["mixing"] is True


def test_finite_recurrence_check(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("recurrence finite orbit 1 2 3 2")
    assert result.ok
    assert result.answer.result["recurrent"] is True


def test_shannon_entropy(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("shannon entropy probs 0.5 0.5 base 2")
    assert result.ok
    assert math.isclose(result.answer.result["entropy"], 1.0)


def test_bernoulli_shift_entropy(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("bernoulli shift entropy probs 0.5 0.5 base 2")
    assert result.ok
    assert math.isclose(result.answer.result["entropy"], 1.0)


def test_symbolic_shift_count(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("symbolic shift count alphabet 2 length 5")
    assert result.ok
    assert result.answer.result["count"] == 32


def test_lyapunov_average_map(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("lyapunov average map expression r*x*(1-x) derivative r*(1-2*x) x0 0.2 steps 20 r 4")
    assert result.ok
    assert "average_log_derivative" in result.answer.result


def test_uniform_invariant_density(expert: ErgodicTheoryExpert) -> None:
    result = expert.run("invariant density uniform interval_length 1")
    assert result.ok
    assert result.answer.result["density"] == 1