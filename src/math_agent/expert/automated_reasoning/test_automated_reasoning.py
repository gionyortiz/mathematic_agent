"""Focused tests for the automated reasoning expert package."""

from __future__ import annotations

from math_agent.expert.automated_reasoning.expert import AutomatedReasoningExpert


def test_define_automated_reasoning() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("define automated reasoning")
    assert result.ok
    assert "definition" in result.answer.result


def test_truth_table() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("truth table p and q")
    assert result.ok
    assert len(result.answer.result["truth_table"]) == 4


def test_tautology() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("is tautology p or not p")
    assert result.ok
    assert result.answer.result["is_tautology"] is True


def test_contradiction() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("is contradiction p and not p")
    assert result.ok
    assert result.answer.result["is_contradiction"] is True


def test_satisfiable() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("is satisfiable p and q")
    assert result.ok
    assert result.answer.result["is_satisfiable"] is True


def test_entailment() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("entails premises p implies q and p conclusion q")
    assert result.ok
    assert result.answer.result["entails"] is True


def test_modus_ponens() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("modus ponens p implies q and p")
    assert result.ok
    assert result.answer.result["conclusion"] == "q"


def test_modus_tollens() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("modus tollens p implies q and not q")
    assert result.ok
    assert result.answer.result["conclusion"] == "not p"


def test_forward_chaining() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("forward chain facts rain rules rain -> wet wet -> slippery")
    assert result.ok
    assert "slippery" in result.answer.result["derived_facts"]


def test_horn_clause_goal() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("horn clause facts a rules a -> b b -> c goal c")
    assert result.ok
    assert result.answer.result["goal_proven"] is True


def test_consistency_false() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("check consistency p and not p")
    assert result.ok
    assert result.answer.result["is_consistent"] is False


def test_equivalence() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("equivalent p implies q and not p or q")
    assert result.ok
    assert result.answer.result["equivalent"] is True


def test_resolution() -> None:
    expert = AutomatedReasoningExpert()
    result = expert.run("resolution clauses p or q, not p")
    assert result.ok
    assert ["q"] in result.answer.result["resolvents"]
