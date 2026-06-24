"""Focused tests for the boolean algebra expert package."""

from __future__ import annotations

from math_agent.expert.boolean_algebra.expert import BooleanAlgebraExpert


def test_define_boolean_algebra() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("define boolean algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_truth_table() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("truth table A and B")
    assert result.ok
    assert len(result.answer.result["truth_table"]) == 4


def test_evaluate_expression() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("evaluate A and not B with A true B false")
    assert result.ok
    assert result.answer.result["value"] is True


def test_and_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("and true false")
    assert result.ok
    assert result.answer.result["value"] is False


def test_or_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("or true false")
    assert result.ok
    assert result.answer.result["value"] is True


def test_not_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("not true")
    assert result.ok
    assert result.answer.result["value"] is False


def test_nand_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("nand true true")
    assert result.ok
    assert result.answer.result["value"] is False


def test_nor_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("nor false false")
    assert result.ok
    assert result.answer.result["value"] is True


def test_xor_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("xor true false")
    assert result.ok
    assert result.answer.result["value"] is True


def test_xnor_gate() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("xnor true true")
    assert result.ok
    assert result.answer.result["value"] is True


def test_demorgan_and() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("demorgan not (A and B)")
    assert result.ok
    assert result.answer.result["transformed"] == "not a or not b"


def test_simplify_identity() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("simplify A and true")
    assert result.ok
    assert result.answer.result["simplified"] == "a"


def test_simplify_complement() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("simplify A and not A")
    assert result.ok
    assert result.answer.result["simplified"] == "false"


def test_tautology() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("is tautology A or not A")
    assert result.ok
    assert result.answer.result["is_tautology"] is True


def test_contradiction() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("is contradiction A and not A")
    assert result.ok
    assert result.answer.result["is_contradiction"] is True


def test_satisfiable() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("is satisfiable A and B")
    assert result.ok
    assert result.answer.result["is_satisfiable"] is True


def test_minterms() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("minterms A and B")
    assert result.ok
    assert len(result.answer.result["minterms"]) == 1


def test_maxterms() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("maxterms A or B")
    assert result.ok
    assert len(result.answer.result["maxterms"]) == 1


def test_gate_description() -> None:
    expert = BooleanAlgebraExpert()
    result = expert.run("gate nand")
    assert result.ok
    assert "functionally complete" in result.answer.result["description"]
