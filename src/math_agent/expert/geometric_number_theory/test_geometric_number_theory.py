"""Tests for the Geometric Number Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import GeometricNumberTheoryExpert


@pytest.fixture()
def expert() -> GeometricNumberTheoryExpert:
    return GeometricNumberTheoryExpert()


def test_definition(expert: GeometricNumberTheoryExpert) -> None:
    result = expert.run("define geometric number theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_pythagorean_triple(expert: GeometricNumberTheoryExpert) -> None:
    result = expert.run("pythagorean triple m 2 n 1")
    assert result.ok
    assert result.answer.result["triple"] == [3, 4, 5]


def test_lattice_distance_squared(expert: GeometricNumberTheoryExpert) -> None:
    result = expert.run("lattice distance squared x1 0 y1 0 x2 3 y2 4")
    assert result.ok
    assert math.isclose(result.answer.result["distance_squared"], 25.0)


def test_pick_interior_points(expert: GeometricNumberTheoryExpert) -> None:
    result = expert.run("pick theorem interior area 12 boundary 10")
    assert result.ok
    assert result.answer.result["interior_points"] == 8


def test_primitive_direction_check(expert: GeometricNumberTheoryExpert) -> None:
    primitive = expert.run("primitive direction a 5 b 12")
    assert primitive.ok
    assert primitive.answer.result["primitive"] is True

    non_primitive = expert.run("primitive direction a 6 b 12")
    assert non_primitive.ok
    assert non_primitive.answer.result["primitive"] is False


def test_sum_two_squares_and_visibility(expert: GeometricNumberTheoryExpert) -> None:
    yes_case = expert.run("sum two squares n 65")
    assert yes_case.ok
    assert yes_case.answer.result["possible"] is True

    no_case = expert.run("sum two squares n 21")
    assert no_case.ok
    assert no_case.answer.result["possible"] is False

    vis = expert.run("visible lattice probability")
    assert vis.ok
    assert math.isclose(vis.answer.result["probability"], 6.0 / (math.pi * math.pi))


def test_explanation_and_knowledge(expert: GeometricNumberTheoryExpert) -> None:
    result = expert.run("pick theorem interior area 6 boundary 8")
    assert result.ok
    assert "Geometric Number Theory Expert Decision" in result.explanation
    assert result.knowledge
    assert any("pick" in note.lower() or "lattice" in note.lower() for note in result.knowledge)
