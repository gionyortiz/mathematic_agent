"""Knowledge base for the Manifold Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "manifold_theory": "A manifold is a topological space locally homeomorphic to Euclidean space, often equipped with smooth structure.",
    "surface_euler_from_genus": "For a closed orientable surface, Euler characteristic is chi = 2 - 2g.",
    "genus_from_surface_euler": "For a closed orientable surface, genus is g = (2 - chi)/2.",
    "product_dimension": "Dimension of a product manifold is additive: dim(M x N) = dim(M) + dim(N).",
    "boundary_dimension": "If M is an n-manifold with boundary, dim(∂M) = n - 1.",
    "tangent_dimension": "For smooth n-manifold M, dim(T_p M) = n at every point p.",
    "connected_sum_surface_genus": "For orientable closed surfaces, genus adds under connected sum: g(S#T)=g(S)+g(T).",
    "gauss_bonnet_total_curvature": "Gauss-Bonnet on closed orientable surfaces: integral K dA = 2*pi*chi.",
    "volume_scaling_dilation": "Under isotropic dilation by factor s in n dimensions, volume scales by s^n.",
    "chart_jacobian_nonsingular": "A smooth chart transition is locally invertible where Jacobian determinant is nonzero.",
    "local_euclidean_check": "Being locally Euclidean of fixed dimension is a defining manifold property.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["manifold_theory"],
    "surface_euler_from_genus": ["surface_euler_from_genus"],
    "genus_from_surface_euler": ["genus_from_surface_euler"],
    "product_dimension": ["product_dimension"],
    "boundary_dimension": ["boundary_dimension"],
    "tangent_dimension": ["tangent_dimension"],
    "connected_sum_surface_genus": ["connected_sum_surface_genus"],
    "gauss_bonnet_total_curvature": ["gauss_bonnet_total_curvature"],
    "volume_scaling_dilation": ["volume_scaling_dilation"],
    "chart_jacobian_nonsingular": ["chart_jacobian_nonsingular"],
    "local_euclidean_check": ["local_euclidean_check"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "manifold_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
