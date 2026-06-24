"""Tests for Markov Chains expert."""

from __future__ import annotations

import pytest

from src.math_agent.expert.markov_chains.expert import MarkovChainsExpert


@pytest.fixture
def expert() -> MarkovChainsExpert:
    return MarkovChainsExpert()


def test_definition(expert: MarkovChainsExpert) -> None:
    result = expert.run("define markov chains")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_one_step_distribution(expert: MarkovChainsExpert) -> None:
    result = expert.run("one step distribution p01 0.3 p10 0.2 pi0 [0.6,0.4]")
    assert result.ok
    assert result.verified
    pi1 = result.answer.result["pi1"]
    assert pi1[0] == pytest.approx(0.6 * 0.7 + 0.4 * 0.2)
    assert pi1[1] == pytest.approx(0.6 * 0.3 + 0.4 * 0.8)


def test_n_step_distribution(expert: MarkovChainsExpert) -> None:
    result = expert.run("n step distribution p01 0.3 p10 0.2 n 3 pi0 [1,0]")
    assert result.ok
    assert result.verified
    pi_n = result.answer.result["pi_n"]
    assert len(pi_n) == 2
    assert sum(pi_n) == pytest.approx(1.0)


def test_stationary_two_state(expert: MarkovChainsExpert) -> None:
    result = expert.run("stationary two state p01 0.3 p10 0.2")
    assert result.ok
    assert result.verified
    pi_star = result.answer.result["pi_star"]
    assert pi_star[0] == pytest.approx(0.2 / 0.5)
    assert pi_star[1] == pytest.approx(0.3 / 0.5)
    assert sum(pi_star) == pytest.approx(1.0)


def test_expected_return_time(expert: MarkovChainsExpert) -> None:
    result = expert.run("expected return time pi 0.25")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_return_time"] == pytest.approx(4.0)


def test_path_probability(expert: MarkovChainsExpert) -> None:
    result = expert.run("path probability p01 0.3 p10 0.2 path [0,1,0]")
    assert result.ok
    assert result.verified
    assert result.answer.result["path_probability"] == pytest.approx(0.3 * 0.2)


def test_spectral_gap_two_state(expert: MarkovChainsExpert) -> None:
    result = expert.run("spectral gap two state p01 0.3 p10 0.2")
    assert result.ok
    assert result.verified
    # lambda2 = 1 - 0.3 - 0.2 = 0.5, gap = 1 - |0.5| = 0.5
    assert result.answer.result["lambda2"] == pytest.approx(0.5)
    assert result.answer.result["spectral_gap"] == pytest.approx(0.5)


def test_total_variation_distance(expert: MarkovChainsExpert) -> None:
    result = expert.run("total variation distance p [0.6,0.4] q [0.3,0.7]")
    assert result.ok
    assert result.verified
    # TV = 0.5 * (|0.6-0.3| + |0.4-0.7|) = 0.3
    assert result.answer.result["tv"] == pytest.approx(0.3)


def test_expected_absorption_steps_geometric(expert: MarkovChainsExpert) -> None:
    result = expert.run("expected absorption steps geometric r 0.2")
    assert result.ok
    assert result.verified
    assert result.answer.result["expected_steps"] == pytest.approx(5.0)


def test_invalid_zero_return_probability(expert: MarkovChainsExpert) -> None:
    result = expert.run("expected return time pi 0")
    assert not result.ok
    assert result.error is not None


def test_invalid_path_state(expert: MarkovChainsExpert) -> None:
    result = expert.run("path probability p01 0.3 p10 0.2 path [0,2,1]")
    assert not result.ok
    assert result.error is not None
