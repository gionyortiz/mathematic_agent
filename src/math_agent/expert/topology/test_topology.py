"""Tests for TopologyExpert."""

from __future__ import annotations

import pytest

from math_agent.expert import TopologyExpert


@pytest.fixture()
def expert() -> TopologyExpert:
    return TopologyExpert()


def test_define_topology(expert: TopologyExpert) -> None:
    result = expert.run("define topology")
    assert result.ok
    assert "definition" in result.answer.result


def test_euler_characteristic_cube(expert: TopologyExpert) -> None:
    result = expert.run("euler characteristic with 8 vertices 12 edges 6 faces")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2
    assert result.verified


def test_euler_characteristic_tetrahedron(expert: TopologyExpert) -> None:
    result = expert.run("euler characteristic with 4 vertices 6 edges 4 faces")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2


def test_euler_characteristic_torus_mesh(expert: TopologyExpert) -> None:
    # A triangulated torus can have chi=0
    result = expert.run("euler characteristic with 1 vertices 3 edges 2 faces")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_euler_from_genus_sphere(expert: TopologyExpert) -> None:
    result = expert.run("euler characteristic from genus 0")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2
    assert result.verified


def test_euler_from_genus_torus(expert: TopologyExpert) -> None:
    result = expert.run("euler characteristic from genus 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_euler_from_genus_3(expert: TopologyExpert) -> None:
    result = expert.run("euler characteristic from genus 3")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == -4


def test_genus_from_euler_sphere(expert: TopologyExpert) -> None:
    result = expert.run("genus from euler 2")
    assert result.ok
    assert result.answer.result["genus"] == 0
    assert result.verified


def test_genus_from_euler_torus(expert: TopologyExpert) -> None:
    result = expert.run("genus from euler 0")
    assert result.ok
    assert result.answer.result["genus"] == 1


def test_genus_from_euler_negative(expert: TopologyExpert) -> None:
    result = expert.run("genus from euler -2")
    assert result.ok
    assert result.answer.result["genus"] == 2


def test_betti_numbers_sphere_2(expert: TopologyExpert) -> None:
    result = expert.run("betti numbers sphere dimension 2")
    assert result.ok
    assert result.answer.result["betti"] == [1, 0, 1]
    assert result.verified


def test_betti_numbers_sphere_3(expert: TopologyExpert) -> None:
    result = expert.run("betti numbers sphere dimension 3")
    assert result.ok
    assert result.answer.result["betti"] == [1, 0, 0, 1]


def test_betti_numbers_sphere_0(expert: TopologyExpert) -> None:
    result = expert.run("betti numbers sphere dimension 0")
    assert result.ok
    assert result.answer.result["betti"] == [2]


def test_is_continuous_polynomial(expert: TopologyExpert) -> None:
    result = expert.run("is x**2 continuous at 1")
    assert result.ok
    assert result.answer.result["continuous"] is True


def test_is_not_continuous(expert: TopologyExpert) -> None:
    result = expert.run("is 1/x continuous at 0")
    assert result.ok
    assert result.answer.result["continuous"] is False


def test_surface_info_sphere(expert: TopologyExpert) -> None:
    result = expert.run("surface sphere")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2
    assert result.answer.result["orientable"] is True


def test_surface_info_torus(expert: TopologyExpert) -> None:
    result = expert.run("surface torus")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0
    assert result.answer.result["genus"] == 1


def test_surface_info_klein_bottle(expert: TopologyExpert) -> None:
    result = expert.run("surface klein bottle")
    assert result.ok
    assert result.answer.result["orientable"] is False
    assert result.answer.result["euler_characteristic"] == 0


def test_surface_info_projective_plane(expert: TopologyExpert) -> None:
    result = expert.run("surface projective plane")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 1
    assert result.answer.result["orientable"] is False


def test_orientable_surface_genus_0(expert: TopologyExpert) -> None:
    result = expert.run("orientable surface genus 0")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2
    assert result.answer.result["orientable"] is True


def test_orientable_surface_genus_2(expert: TopologyExpert) -> None:
    result = expert.run("orientable surface genus 2")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == -2
    assert result.answer.result["genus"] == 2


def test_non_orientable_surface_crosscap_1(expert: TopologyExpert) -> None:
    result = expert.run("non orientable surface crosscap 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 1
    assert result.answer.result["orientable"] is False


def test_non_orientable_surface_crosscap_2(expert: TopologyExpert) -> None:
    result = expert.run("non orientable surface crosscap 2")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_cw_complex_sphere(expert: TopologyExpert) -> None:
    # S^2 as CW: 1 zero-cell, 0 one-cells, 1 two-cell → chi = 1+1 = 2
    result = expert.run("cw complex cells 1 0 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2


def test_cw_complex_torus(expert: TopologyExpert) -> None:
    # Minimal CW for torus: 1 vertex, 2 edges, 1 face → chi = 1-2+1 = 0
    result = expert.run("cw complex cells 1 2 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 0


def test_fundamental_group_sphere(expert: TopologyExpert) -> None:
    result = expert.run("fundamental group sphere")
    assert result.ok
    assert result.answer.result["group"] == "trivial (1)"
    assert result.verified


def test_fundamental_group_torus(expert: TopologyExpert) -> None:
    result = expert.run("fundamental group torus")
    assert result.ok
    assert result.answer.result["abelian"] is True
    assert "Z x Z" in result.answer.result["group"]


def test_fundamental_group_klein_bottle(expert: TopologyExpert) -> None:
    result = expert.run("fundamental group klein bottle")
    assert result.ok
    assert result.answer.result["abelian"] is False


def test_covering_euler(expert: TopologyExpert) -> None:
    result = expert.run("covering space euler degree 3 base_euler 2")
    assert result.ok
    assert result.answer.result["cover_euler"] == 6
    assert result.verified


def test_covering_euler_torus(expert: TopologyExpert) -> None:
    result = expert.run("covering space euler degree 4 base_euler 0")
    assert result.ok
    assert result.answer.result["cover_euler"] == 0


def test_handlebody_genus_0(expert: TopologyExpert) -> None:
    result = expert.run("handlebody genus 0")
    assert result.ok
    assert result.answer.result["boundary_euler"] == 2


def test_handlebody_genus_2(expert: TopologyExpert) -> None:
    result = expert.run("handlebody genus 2")
    assert result.ok
    assert result.answer.result["boundary_euler"] == -2
    assert result.answer.result["first_homology_rank"] == 2


def test_compare_invariants_same(expert: TopologyExpert) -> None:
    result = expert.run("compare invariants euler1 2 genus1 0 euler2 2 genus2 0")
    assert result.ok
    assert result.answer.result["likely_homeomorphic"] is True
    assert result.verified


def test_compare_invariants_different(expert: TopologyExpert) -> None:
    result = expert.run("compare invariants euler1 2 genus1 0 euler2 0 genus2 1")
    assert result.ok
    assert result.answer.result["likely_homeomorphic"] is False


def test_parse_error_unknown(expert: TopologyExpert) -> None:
    result = expert.run("random nonsense query xyz")
    assert result.ok is False
