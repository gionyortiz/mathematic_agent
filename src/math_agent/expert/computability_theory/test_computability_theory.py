"""Focused tests for the computability theory expert package."""

from __future__ import annotations

from math_agent.expert.computability_theory.expert import ComputabilityTheoryExpert


def test_define_computability_theory() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("define computability theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_decidable() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("define decidable")
    assert result.ok
    assert "halts" in result.answer.result["definition"].lower()


def test_classify_halting_problem() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("classify problem halting problem")
    assert result.ok
    assert result.answer.result["classification"] == "undecidable, recognizable"


def test_classify_fa_emptiness() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("classify problem finite automaton emptiness")
    assert result.ok
    assert result.answer.result["classification"] == "decidable"


def test_classify_regular_membership() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("classify problem regular language membership")
    assert result.ok
    assert result.answer.result["classification"] == "decidable"


def test_classify_language_decidable() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("classify language decidable")
    assert result.ok
    assert result.answer.result["classification"] == "decidable"


def test_classify_language_recognizable() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("classify language recognizable")
    assert result.ok
    assert result.answer.result["classification"] == "recognizable"


def test_reduction_concept() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("reduction concept A to B")
    assert result.ok
    assert "<=" in result.answer.result["core_rule"]


def test_rice_theorem_property() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("rice theorem property nontrivial semantic property")
    assert result.ok
    assert "undecidable" in result.answer.result["classification"]


def test_diagonalization_concept() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("diagonalization concept")
    assert result.ok
    assert "diagonal" in result.answer.result["idea"].lower()


def test_universal_tm_concept() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("universal turing machine concept")
    assert result.ok
    assert "simulates" in result.answer.result["definition"].lower()


def test_recursive_vs_re() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("recursive vs recursively enumerable")
    assert result.ok
    assert "subset" in result.answer.result["relation"].lower()


def test_semi_decidable_vs_decidable() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("semi decidable vs decidable")
    assert result.ok
    assert "iff" in result.answer.result["criterion"].lower()


def test_finite_automaton_not_turing_complete() -> None:
    expert = ComputabilityTheoryExpert()
    result = expert.run("can finite automaton be turing complete")
    assert result.ok
    assert result.answer.result["finite_automaton_turing_complete"] is False
