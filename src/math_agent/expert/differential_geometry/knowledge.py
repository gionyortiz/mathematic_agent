"""Knowledge base for the Differential Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "differential_geometry": (
        "Differential geometry studies smooth curves, surfaces, and manifolds using calculus and linear algebra."
    ),
    "manifold": (
        "A smooth manifold is a space locally modeled on Euclidean space with smooth coordinate transitions."
    ),
    "tangent_vector": (
        "For a parametrized curve r(t), the tangent vector is r'(t)."
    ),
    "unit_tangent": (
        "The unit tangent is T=r'/||r'|| when speed is nonzero."
    ),
    "curve_speed": (
        "Curve speed is ||r'(t)||, the magnitude of the velocity vector."
    ),
    "curvature": (
        "For a planar curve (x(t),y(t)), curvature is |x'y''-y'x''|/(x'^2+y'^2)^(3/2)."
    ),
    "first_fundamental_form": (
        "The first fundamental form is ds^2=E du^2 + 2F du dv + G dv^2."
    ),
    "gaussian_curvature": (
        "Gaussian curvature is K=k1*k2, the product of principal curvatures."
    ),
    "mean_curvature": (
        "Mean curvature is H=(k1+k2)/2, the average of principal curvatures."
    ),
    "normal_curvature": (
        "Normal curvature in principal directions satisfies k_n=k1 cos^2(theta)+k2 sin^2(theta)."
    ),
    "principal_curvatures": (
        "Principal curvatures satisfy roots of lambda^2 - 2H lambda + K = 0."
    ),
    "geodesic": (
        "On a flat plane, geodesics are straight lines with constant velocity."
    ),
    "isometry": (
        "Isometries preserve the first fundamental form coefficients in matching coordinates."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["differential_geometry", "manifold"],
    "tangent_vector": ["tangent_vector", "curve_speed"],
    "unit_tangent": ["unit_tangent", "tangent_vector"],
    "curve_speed": ["curve_speed", "tangent_vector"],
    "curvature": ["curvature", "curve_speed"],
    "first_fundamental_form": ["first_fundamental_form"],
    "gaussian_curvature": ["gaussian_curvature", "principal_curvatures"],
    "mean_curvature": ["mean_curvature", "principal_curvatures"],
    "normal_curvature": ["normal_curvature", "principal_curvatures"],
    "principal_curvatures_from_KH": ["principal_curvatures", "gaussian_curvature", "mean_curvature"],
    "flat_geodesic_step": ["geodesic"],
    "isometric_check": ["isometry", "first_fundamental_form"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "differential_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
