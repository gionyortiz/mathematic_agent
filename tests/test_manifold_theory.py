"""Top-level mirror tests for Manifold Theory expert."""

from __future__ import annotations

from src.math_agent.expert.manifold_theory.test_manifold_theory import (  # noqa: F401
    expert,
    test_boundary_dimension,
    test_chart_jacobian_nonsingular,
    test_connected_sum_surface_genus,
    test_definition,
    test_gauss_bonnet_total_curvature,
    test_genus_from_surface_euler,
    test_invalid_negative_genus,
    test_local_euclidean_check,
    test_product_dimension,
    test_surface_euler_from_genus,
    test_tangent_dimension,
    test_volume_scaling_dilation,
)

__all__ = [
    "expert",
    "test_definition",
    "test_surface_euler_from_genus",
    "test_genus_from_surface_euler",
    "test_product_dimension",
    "test_boundary_dimension",
    "test_tangent_dimension",
    "test_connected_sum_surface_genus",
    "test_gauss_bonnet_total_curvature",
    "test_volume_scaling_dilation",
    "test_chart_jacobian_nonsingular",
    "test_local_euclidean_check",
    "test_invalid_negative_genus",
]
