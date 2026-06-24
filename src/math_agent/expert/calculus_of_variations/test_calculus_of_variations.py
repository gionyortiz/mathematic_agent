"""Focused tests for the calculus_of_variations expert package."""

from __future__ import annotations

from math_agent.expert.calculus_of_variations.expert import CalculusOfVariationsExpert


def test_define_calculus_of_variations() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("define calculus of variations")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_functional() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("define functional")
    assert result.ok
    assert "definition" in result.answer.result


def test_euler_lagrange_simple_kinetic_potential() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("euler lagrange L 1/2*yp^2 - 1/2*y^2")
    assert result.ok
    assert result.answer.result["equation"] == "-y - ypp = 0"


def test_euler_lagrange_positive_potential() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("euler lagrange L yp^2 + y^2")
    assert result.ok
    assert result.answer.result["equation"] == "2*y - 2*ypp = 0"


def test_variational_derivative() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("variational derivative L 1/2*yp^2 - 1/2*y^2")
    assert result.ok
    assert "variational_derivative" in result.answer.result


def test_stationary_path_free_particle() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("stationary path L 1/2*yp^2")
    assert result.ok
    assert result.answer.result["stationary_condition"] == "-ypp = 0"


def test_natural_boundary_condition() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("natural boundary condition L yp^2 endpoint free")
    assert result.ok
    assert result.answer.result["natural_boundary_condition"] == "2*yp = 0"


def test_shortest_path_functional() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("shortest path functional")
    assert result.ok
    assert "sqrt" in result.answer.result["functional"]


def test_action_principle() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("action principle L 1/2*m*yp^2 - V(y)")
    assert result.ok
    assert "equation" in result.answer.result


def test_lagrangian_mechanics_bridge() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("lagrangian mechanics L 1/2*m*v^2 - V(x)")
    assert result.ok
    assert "mechanics_form" in result.answer.result


def test_second_variation_concept() -> None:
    expert = CalculusOfVariationsExpert()
    result = expert.run("second variation concept")
    assert result.ok
    assert "second_variation" in result.answer.result
