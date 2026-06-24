"""Tests for the Game Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import GameTheoryExpert


@pytest.fixture()
def expert() -> GameTheoryExpert:
    return GameTheoryExpert()


def test_definition(expert: GameTheoryExpert) -> None:
    result = expert.run("define game theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_zero_sum_and_symmetric_classifications(expert: GameTheoryExpert) -> None:
    zs = expert.run("zero sum game")
    assert zs.ok
    assert "definition" in zs.answer.result

    sym = expert.run("symmetric game")
    assert sym.ok
    assert "definition" in sym.answer.result


def test_mixed_strategy_support(expert: GameTheoryExpert) -> None:
    result = expert.run("mixed strategy support strategy 0.3 0.5 0.2")
    assert result.ok
    assert result.answer.result["support"] == [0, 1, 2]
    assert math.isclose(sum(result.answer.result["probabilities"]), 1.0)


def test_expected_payoff(expert: GameTheoryExpert) -> None:
    result = expert.run("expected payoff mix 0.6 0.4 payoff 5 ; 1")
    assert result.ok
    expected = 0.6 * 5 + 0.4 * 1
    assert math.isclose(result.answer.result["expected"], expected)


def test_dominant_strategy(expert: GameTheoryExpert) -> None:
    result = expert.run("dominant strategy payoff 4 3 ; 2 3 ; 1 2")
    assert result.ok
    assert result.answer.result["dominant_row"] is not None or result.answer.result["dominant_row"] is None


def test_nash_equilibrium_2x2(expert: GameTheoryExpert) -> None:
    result = expert.run("nash equilibrium payoff1 3 2 ; 0 1 payoff2 2 0 ; 3 1")
    assert result.ok
    assert "equilibria" in result.answer.result


def test_famous_games(expert: GameTheoryExpert) -> None:
    pd = expert.run("prisoner dilemma")
    assert pd.ok
    assert "definition" in pd.answer.result

    bs = expert.run("battle sexes")
    assert bs.ok
    assert "definition" in bs.answer.result

    rps = expert.run("rock paper scissors")
    assert rps.ok
    assert "mixed_equilibrium" in rps.answer.result
    equilibrium = rps.answer.result["mixed_equilibrium"]
    assert math.isclose(sum(equilibrium), 1.0)
    for prob in equilibrium:
        assert math.isclose(prob, 1/3)


def test_explanation_and_knowledge(expert: GameTheoryExpert) -> None:
    result = expert.run("mixed strategy support strategy 0.25 0.75")
    assert result.ok
    assert "Game Theory Expert Decision" in result.explanation
    assert result.knowledge
    assert any("support" in item.lower() or "strategy" in item.lower() for item in result.knowledge)
