"""Tests for the Geometric Algebra expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import GeometricAlgebraExpert


@pytest.fixture()
def expert() -> GeometricAlgebraExpert:
    return GeometricAlgebraExpert()


def test_definition(expert: GeometricAlgebraExpert) -> None:
    result = expert.run("define geometric algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_geometric_product_2d(expert: GeometricAlgebraExpert) -> None:
    result = expert.run("geometric product a1 1 a2 2 b1 3 b2 4")
    assert result.ok
    assert math.isclose(result.answer.result["scalar_part"], 11.0)
    assert math.isclose(result.answer.result["bivector_e12_part"], -2.0)


def test_inner_and_outer_products(expert: GeometricAlgebraExpert) -> None:
    inner = expert.run("inner product a1 1 a2 2 b1 3 b2 4")
    assert inner.ok
    assert math.isclose(inner.answer.result["inner"], 11.0)

    outer = expert.run("outer product a1 1 a2 2 b1 3 b2 4")
    assert outer.ok
    assert math.isclose(outer.answer.result["outer_e12"], -2.0)


def test_norm_and_inverse(expert: GeometricAlgebraExpert) -> None:
    norm = expert.run("norm vector x 3 y 4")
    assert norm.ok
    assert math.isclose(norm.answer.result["norm"], 5.0)

    inv = expert.run("inverse vector x 3 y 4")
    assert inv.ok
    expected = [3.0 / 25.0, 4.0 / 25.0]
    got = inv.answer.result["inverse"]
    assert len(got) == 2
    assert math.isclose(got[0], expected[0])
    assert math.isclose(got[1], expected[1])


def test_rotor_from_angle(expert: GeometricAlgebraExpert) -> None:
    result = expert.run("rotor from angle theta 90")
    assert result.ok
    assert math.isclose(result.answer.result["scalar"], math.cos(math.pi / 4.0))
    assert math.isclose(result.answer.result["bivector_e12"], -math.sin(math.pi / 4.0))


def test_reflection_2d(expert: GeometricAlgebraExpert) -> None:
    result = expert.run("reflection x 1 y 2 nx 0 ny 1")
    assert result.ok
    reflected = result.answer.result["reflected"]
    assert len(reflected) == 2
    assert math.isclose(reflected[0], 1.0)
    assert math.isclose(reflected[1], -2.0)


def test_explanation_and_knowledge(expert: GeometricAlgebraExpert) -> None:
    result = expert.run("outer product a1 2 a2 1 b1 3 b2 5")
    assert result.ok
    assert "Geometric Algebra Expert Decision" in result.explanation
    assert result.knowledge
    assert any("outer" in note.lower() or "bivector" in note.lower() for note in result.knowledge)
