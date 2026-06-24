"""Tests for FiniteElementMethodsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FiniteElementMethodsExpert


@pytest.fixture()
def expert() -> FiniteElementMethodsExpert:
    return FiniteElementMethodsExpert()


def test_define_finite_element_methods(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("define finite element methods")
    assert result.ok
    assert "definition" in result.answer.result


def test_uniform_mesh(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("uniform mesh length 10 elements 5")
    assert result.ok
    assert result.answer.result["node_count"] == 6
    assert math.isclose(result.answer.result["element_length"], 2.0)


def test_degrees_of_freedom(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("degrees of freedom nodes 6 fixed 2")
    assert result.ok
    assert result.answer.result["degrees_of_freedom"] == 4


def test_bar_element_stiffness(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("linear bar stiffness young 200 area 0.5 length 2")
    assert result.ok
    expected = [[50.0, -50.0], [-50.0, 50.0]]
    assert result.answer.result["matrix"] == expected


def test_bar_element_mass_matrix(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("bar mass matrix density 2 area 3 length 6")
    assert result.ok
    coefficient = 2 * 3 * 6 / 6
    expected = [[2 * coefficient, coefficient], [coefficient, 2 * coefficient]]
    assert result.answer.result["matrix"] == expected
    assert math.isclose(result.answer.result["total_mass"], 36.0)


def test_bar_lumped_mass_vector(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("bar lumped mass density 2 area 3 length 6")
    assert result.ok
    assert result.answer.result["lumped_mass_vector"] == [18.0, 18.0]


def test_bar_axial_stress(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("bar stress young 200 length 2 u1 0.0 u2 0.1 area 3")
    assert result.ok
    expected_strain = (0.1 - 0.0) / 2
    expected_stress = 200 * expected_strain
    expected_force = expected_stress * 3
    assert math.isclose(result.answer.result["strain"], expected_strain)
    assert math.isclose(result.answer.result["stress"], expected_stress)
    assert math.isclose(result.answer.result["internal_force"], expected_force)


def test_bar_strain_energy(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("bar strain energy young 100 area 2 length 4 u1 0.0 u2 0.2")
    assert result.ok
    stiffness = 100 * 2 / 4
    expected = 0.5 * stiffness * (0.2 - 0.0) ** 2
    assert math.isclose(result.answer.result["strain_energy"], expected)


def test_linear_shape_functions(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("shape functions xi 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["n1"], 0.375)
    assert math.isclose(result.answer.result["n2"], 0.625)
    assert result.answer.result["dn_dxi"] == [-0.5, 0.5]


def test_bar_chain_stiffness(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("assembled stiffness young 100 area 1 length 2 elements 2")
    assert result.ok
    expected = [
        [100.0, -100.0, 0.0],
        [-100.0, 200.0, -100.0],
        [0.0, -100.0, 100.0],
    ]
    assert result.answer.result["matrix"] == expected


def test_triangle_element_stiffness(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("triangle stiffness x1 0 y1 0 x2 1 y2 0 x3 0 y3 1 conductivity 2 thickness 3")
    assert result.ok
    expected = [
        [6.0, -3.0, -3.0],
        [-3.0, 3.0, 0.0],
        [-3.0, 0.0, 3.0],
    ]
    assert result.answer.result["matrix"] == expected


def test_uniform_bar_load_vector(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("uniform load vector q 10 length 2 elements 2")
    assert result.ok
    assert result.answer.result["load_vector"] == [5.0, 10.0, 5.0]


def test_eliminate_dirichlet_bc(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run(
        "boundary condition elimination young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0"
    )
    assert result.ok
    assert result.answer.result["free_dofs"] == [1, 2]
    assert result.answer.result["reduced_matrix"] == [[200.0, -100.0], [-100.0, 100.0]]
    assert result.answer.result["reduced_rhs"] == [0.0, 10.0]
    assert result.answer.result["reduced_solution"] == [0.1, 0.2]
    assert result.answer.result["full_displacements"] == [0.0, 0.1, 0.2]


def test_solve_displacements_alias(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("solve displacements young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0")
    assert result.ok
    assert result.answer.result["full_displacements"] == [0.0, 0.1, 0.2]


def test_reaction_forces(expert: FiniteElementMethodsExpert) -> None:
    result = expert.run("reaction forces young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0")
    assert result.ok
    # Fixed reaction should balance the external nodal load of +10.
    assert math.isclose(result.answer.result["fixed_reaction"], -10.0)