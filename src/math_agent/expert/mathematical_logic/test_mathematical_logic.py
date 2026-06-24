"""Tests for Mathematical Logic expert."""

from __future__ import annotations

import pytest

from src.math_agent.expert.mathematical_logic.expert import MathematicalLogicExpert


@pytest.fixture
def expert() -> MathematicalLogicExpert:
    return MathematicalLogicExpert()


def test_definition(expert: MathematicalLogicExpert) -> None:
    result = expert.run("define mathematical logic")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_tautology_check_true(expert: MathematicalLogicExpert) -> None:
    result = expert.run("tautology check formula (A | ~A)")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_tautology"] is True


def test_tautology_check_false(expert: MathematicalLogicExpert) -> None:
    result = expert.run("tautology check formula (A & ~A)")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_tautology"] is False


def test_satisfiability_true(expert: MathematicalLogicExpert) -> None:
    result = expert.run("satisfiability formula (A & B)")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_satisfiable"] is True


def test_satisfiability_false(expert: MathematicalLogicExpert) -> None:
    result = expert.run("satisfiability formula (A & ~A)")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_satisfiable"] is False


def test_truth_table(expert: MathematicalLogicExpert) -> None:
    result = expert.run("truth table formula (A & B)")
    assert result.ok
    assert result.verified
    assert isinstance(result.answer.result["truth_table"], list)
    assert len(result.answer.result["truth_table"]) > 0


def test_evaluate_formula_true(expert: MathematicalLogicExpert) -> None:
    result = expert.run("evaluate formula (A | B) A true B false")
    assert result.ok
    assert result.verified
    assert result.answer.result["result"] is True


def test_evaluate_formula_false(expert: MathematicalLogicExpert) -> None:
    result = expert.run("evaluate formula (A & B) A true B false")
    assert result.ok
    assert result.verified
    assert result.answer.result["result"] is False


def test_de_morgan_equivalence(expert: MathematicalLogicExpert) -> None:
    result = expert.run("de morgan equivalence formula (A & B)")
    assert result.ok
    assert result.verified
    assert "original" in result.answer.result
    assert "equivalent" in result.answer.result


def test_dnf_conversion(expert: MathematicalLogicExpert) -> None:
    result = expert.run("dnf conversion formula (A | (B & C))")
    assert result.ok
    assert "dnf" in result.answer.result


def test_cnf_conversion(expert: MathematicalLogicExpert) -> None:
    result = expert.run("cnf conversion formula ((A | B) & (C | D))")
    assert result.ok
    assert "cnf" in result.answer.result


def test_model_count_none(expert: MathematicalLogicExpert) -> None:
    result = expert.run("model count formula (A & ~A)")
    assert result.ok
    assert result.verified
    assert result.answer.result["model_count"] == 0


def test_model_count_some(expert: MathematicalLogicExpert) -> None:
    result = expert.run("model count formula (A | B)")
    assert result.ok
    assert result.verified
    assert result.answer.result["model_count"] > 0


def test_entailment_true(expert: MathematicalLogicExpert) -> None:
    result = expert.run("entailment check premise (A & B) conclusion A")
    assert result.ok
    assert result.verified
    assert result.answer.result["entails"] is True


def test_entailment_false(expert: MathematicalLogicExpert) -> None:
    result = expert.run("entailment check premise A conclusion (A & B)")
    assert result.ok
    assert result.verified
    assert result.answer.result["entails"] is False
