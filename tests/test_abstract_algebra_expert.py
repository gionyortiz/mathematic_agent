"""Tests for the AbstractAlgebraExpert package."""

from __future__ import annotations

from math_agent.expert import AbstractAlgebraExpert


def test_group_definition() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("define group")
    assert result.ok
    assert result.answer.topic == "group"
    assert "group" in result.answer.conclusion.lower()
    assert result.verified


def test_ring_definition() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("ring properties")
    assert result.ok
    assert result.answer.topic == "ring"
    assert "axioms" in result.answer.result or "operations" in result.answer.result
    assert result.verified


def test_algebra_bridge() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("simplify (x + 1)^2")
    assert result.ok
    assert result.answer.topic == "symbolic_algebra"
    assert "x**2 + 2*x + 1" in str(result.answer.result)
    assert result.verified


def test_examples() -> None:
    expert = AbstractAlgebraExpert()
    for query in expert.examples():
        assert expert.run(query).ok


def test_z7_is_field() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("is Z_7 a field?")
    assert result.ok
    assert result.answer.topic == "modular_structure"
    assert result.answer.result["is_field"] is True
    assert result.verified


def test_z12_is_not_field() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("is Z_12 a field?")
    assert result.ok
    assert result.answer.topic == "modular_structure"
    assert result.answer.result["is_field"] is False
    assert result.verified


def test_generators_of_z10() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("find generators of Z_10 under addition")
    assert result.ok
    assert result.answer.topic == "cyclic_group"
    assert result.answer.result["generators"] == [1, 3, 7, 9]
    assert result.verified


def test_homomorphism_explanation() -> None:
    expert = AbstractAlgebraExpert()
    result = expert.run("homomorphism properties")
    assert result.ok
    assert result.answer.topic == "homomorphism"
    assert "kernel" in result.answer.result
    assert result.verified
