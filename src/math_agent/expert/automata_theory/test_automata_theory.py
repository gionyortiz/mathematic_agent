"""Focused tests for the automata theory expert package."""

from __future__ import annotations

from math_agent.expert.automata_theory.expert import AutomataTheoryExpert


def test_define_dfa() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("define dfa")
    assert result.ok
    assert "definition" in result.answer.result


def test_chomsky_hierarchy() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("chomsky hierarchy")
    assert result.ok
    assert len(result.answer.result["hierarchy"]) == 4


def test_simulate_dfa_ends_with_1_accept() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("simulate dfa ends with 1 input 10101")
    assert result.ok
    assert result.answer.result["accepted"] is True


def test_simulate_dfa_ends_with_1_reject() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("simulate dfa ends with 1 input 10100")
    assert result.ok
    assert result.answer.result["accepted"] is False


def test_simulate_even_ones() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("simulate dfa even ones input 1011")
    assert result.ok
    assert result.answer.result["accepted"] is False


def test_regex_binary_ends_with_1() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("regex binary ends with 1")
    assert result.ok
    assert result.answer.result["regex"] == "(0|1)*1"


def test_determinism_check() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("is deterministic transitions q0 0 q1 q0 1 q0 q1 0 q1 q1 1 q0")
    assert result.ok
    assert result.answer.result["is_deterministic"] is True


def test_reachable_states() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("reachable states start q0 transitions q0 0 q1 q1 1 q2 q3 0 q3")
    assert result.ok
    assert set(result.answer.result["reachable_states"]) == {"q0", "q1", "q2"}


def test_dead_states() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("dead states accept q2 transitions q0 0 q1 q1 1 q2 q3 0 q3")
    assert result.ok
    assert "q3" in result.answer.result["dead_states"]


def test_grammar_type() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("grammar type rule S -> aSb")
    assert result.ok
    assert "context-free" in result.answer.result["classification"]


def test_language_class_anbn() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("language class a^n b^n")
    assert result.ok
    assert "context-free" in result.answer.result["classification"]


def test_language_class_anbncn() -> None:
    expert = AutomataTheoryExpert()
    result = expert.run("language class a^n b^n c^n")
    assert result.ok
    assert "context-sensitive" in result.answer.result["classification"]
