"""Tests for ExteriorAlgebraExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ExteriorAlgebraExpert


@pytest.fixture()
def expert() -> ExteriorAlgebraExpert:
    return ExteriorAlgebraExpert()


def test_define_exterior_algebra(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("define exterior algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_wedge_r3(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("wedge r3 u 1 2 3 v 4 5 6")
    assert result.ok
    assert result.answer.result["bivector"] == [-3, -6, -3]


def test_alternating_check(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("alternating check vector 1 2 3")
    assert result.ok
    assert result.answer.result["alternating"] is True
    assert result.answer.result["wedge"] == [0, 0, 0]


def test_antisymmetry_check(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("antisymmetry check u 1 2 0 v -1 3 2")
    assert result.ok
    assert result.answer.result["antisymmetric"] is True


def test_k_form_dimension(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("k form dimension n 5 k 2")
    assert result.ok
    assert result.answer.result["dimension"] == 10


def test_exterior_square_dimension(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("exterior square dimension n 6")
    assert result.ok
    assert result.answer.result["dimension"] == 15


def test_hodge_dual_bivector_r3(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("hodge dual bivector r3 b12 1 b13 2 b23 3")
    assert result.ok
    assert result.answer.result["dual_vector"] == [3, -2, 1]


def test_oriented_area_from_wedge(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("oriented area from wedge u 1 0 0 v 0 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 5.0)


def test_decomposable_bivector_true(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("decomposable bivector check r4 p12 1 p13 0 p14 0 p23 0 p24 0 p34 0")
    assert result.ok
    assert result.answer.result["decomposable"] is True


def test_decomposable_bivector_false(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("decomposable bivector check r4 p12 1 p13 1 p14 0 p23 1 p24 0 p34 1")
    assert result.ok
    assert result.answer.result["decomposable"] is False


def test_interior_product_vector_bivector_r3(expert: ExteriorAlgebraExpert) -> None:
    result = expert.run("interior product vector bivector r3 v 1 2 3 b12 2 b13 -1 b23 4")
    assert result.ok
    assert result.answer.result["contraction"] == [1, 10, -7]