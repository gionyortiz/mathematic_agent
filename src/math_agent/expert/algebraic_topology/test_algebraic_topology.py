"""Focused tests for the algebraic topology expert package."""

from __future__ import annotations

from math_agent.expert.algebraic_topology.expert import AlgebraicTopologyExpert


def test_define_homotopy() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("define homotopy")
    assert result.ok
    assert "definition" in result.answer.result


def test_fundamental_group_circle() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("fundamental group of circle")
    assert result.ok
    assert result.answer.result["fundamental_group"] == "Z"


def test_fundamental_group_torus() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("fundamental group of torus")
    assert result.ok
    assert result.answer.result["fundamental_group"] == "Z x Z"


def test_betti_numbers_sphere() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("betti numbers sphere")
    assert result.ok
    assert result.answer.result["betti_numbers"] == [1, 0, 1]


def test_euler_characteristic_from_cells() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("euler characteristic vertices 4 edges 6 faces 4")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2


def test_euler_characteristic_from_betti() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("euler characteristic betti 1 2 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_surface_invariant_torus() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("surface invariant torus")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_surface_invariant_klein_bottle() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("surface invariant klein bottle")
    assert result.ok
    assert result.answer.result["orientable"] is False


def test_orientable_surface_classification() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("classification orientable genus 3")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == -4


def test_nonorientable_surface_classification() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("classification nonorientable genus 4")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == -2


def test_simplicial_complex_counts() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("simplicial complex vertices 4 edges 5 faces 2")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 1


def test_connected_components() -> None:
    expert = AlgebraicTopologyExpert()
    result = expert.run("connected components vertices 5 edges 0 1 1 2 3 4")
    assert result.ok
    assert result.answer.result["components"] == 2
