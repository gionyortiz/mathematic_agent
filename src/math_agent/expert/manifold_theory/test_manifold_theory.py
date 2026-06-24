"""Tests for Manifold Theory expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.manifold_theory.expert import ManifoldTheoryExpert


@pytest.fixture
def expert() -> ManifoldTheoryExpert:
    return ManifoldTheoryExpert()


def test_definition(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("define manifold theory")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_surface_euler_from_genus(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("surface euler from genus g 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["chi"] == pytest.approx(-4)


def test_genus_from_surface_euler(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("genus from surface euler chi -2")
    assert result.ok
    assert result.verified
    assert result.answer.result["genus"] == pytest.approx(2.0)


def test_product_dimension(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("product dimension m 2 n 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["dimension"] == 5


def test_boundary_dimension(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("boundary dimension n 4")
    assert result.ok
    assert result.verified
    assert result.answer.result["boundary_dimension"] == 3


def test_tangent_dimension(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("tangent dimension n 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["tangent_dimension"] == 5


def test_connected_sum_surface_genus(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("connected sum surface genus g1 2 g2 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["genus"] == 5


def test_gauss_bonnet_total_curvature(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("gauss bonnet total curvature chi 2")
    assert result.ok
    assert result.verified
    assert result.answer.result["total_curvature"] == pytest.approx(4.0 * math.pi)


def test_volume_scaling_dilation(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("volume scaling dilation scale 2 n 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["scale_factor"] == pytest.approx(8.0)


def test_chart_jacobian_nonsingular(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("chart jacobian nonsingular det 0.2")
    assert result.ok
    assert result.verified
    assert result.answer.result["nonsingular"] is True


def test_local_euclidean_check(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("local euclidean check n 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_locally_euclidean"] is True


def test_invalid_negative_genus(expert: ManifoldTheoryExpert) -> None:
    result = expert.run("surface euler from genus g -1")
    assert not result.ok
    assert result.error is not None
