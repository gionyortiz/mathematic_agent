"""Knowledge base for the Hyperbolic Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "hyperbolic_geometry": (
        "Hyperbolic geometry is non-Euclidean geometry of constant negative curvature. "
        "Its triangles have angle sum less than 180 degrees and there are infinitely many parallels."
    ),
    "negative_curvature": "A hyperbolic plane with curvature radius R has Gaussian curvature K=-1/R^2.",
    "poincare_disk": "The Poincare disk model uses the unit disk with a conformal hyperbolic metric.",
    "upper_half_plane": "The upper half-plane model consists of points (x,y) with y>0.",
    "hyperboloid_model": "The hyperboloid model uses points with Minkowski norm -1 and x0>0.",
    "klein_model": "The Klein disk model maps geodesics to Euclidean chords inside the unit disk.",
    "minkowski_inner_product": "Minkowski inner product in signature (-,+,+) is -u0v0+u1v1+u2v2.",
    "geodesics": "Geodesics are locally shortest paths; their Euclidean appearance depends on model.",
    "parallel_lines": "Hyperbolic geometry admits infinitely many non-intersecting geodesics through an external point.",
    "angle_of_parallelism": "Angle of parallelism is Pi(d)=2*atan(exp(-d/R)).",
    "hyperbolic_distance": "Model-specific distance formulas commonly use acosh expressions.",
    "hyperbolic_triangle": "Hyperbolic triangle area equals R^2 times angle defect in radians.",
    "angle_defect": "Angle defect is 180-(A+B+C) in degrees.",
    "hyperbolic_law_of_cosines": "cosh(c/R)=cosh(a/R)cosh(b/R)-sinh(a/R)sinh(b/R)cos(C).",
    "hyperbolic_law_of_sines": "sinh(a/R)/sin(A)=sinh(b/R)/sin(B)=sinh(c/R)/sin(C).",
    "hyperbolic_circle": "Circumference is 2*pi*R*sinh(r/R); area is 2*pi*R^2*(cosh(r/R)-1).",
    "hyperbolic_isometry": "In PSL(2,R), |trace|<2 elliptic, =2 parabolic, >2 hyperbolic.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["hyperbolic_geometry", "negative_curvature", "parallel_lines"],
    "curvature_from_radius": ["negative_curvature"],
    "radius_from_curvature": ["negative_curvature"],
    "poincare_disk_check": ["poincare_disk"],
    "upper_half_plane_check": ["upper_half_plane"],
    "poincare_metric_factor": ["poincare_disk"],
    "poincare_distance": ["poincare_disk", "hyperbolic_distance"],
    "upper_half_plane_distance": ["upper_half_plane", "hyperbolic_distance"],
    "minkowski_inner": ["minkowski_inner_product", "hyperboloid_model"],
    "hyperboloid_check": ["hyperboloid_model"],
    "hyperboloid_distance": ["hyperboloid_model", "hyperbolic_distance"],
    "disk_to_hyperboloid": ["poincare_disk", "hyperboloid_model"],
    "hyperboloid_to_disk": ["hyperboloid_model", "poincare_disk"],
    "poincare_to_klein": ["poincare_disk", "klein_model"],
    "klein_to_poincare": ["klein_model", "poincare_disk"],
    "hyperbolic_circle_circumference": ["hyperbolic_circle"],
    "hyperbolic_disk_area": ["hyperbolic_circle"],
    "angle_defect": ["angle_defect", "hyperbolic_triangle"],
    "triangle_area_from_angles": ["hyperbolic_triangle", "angle_defect"],
    "law_cosines_side": ["hyperbolic_law_of_cosines"],
    "law_cosines_angle": ["hyperbolic_law_of_cosines"],
    "law_sines_side": ["hyperbolic_law_of_sines"],
    "angle_of_parallelism": ["angle_of_parallelism", "parallel_lines"],
    "geodesic_circle_curvature": ["hyperbolic_circle"],
    "psl2r_isometry_classification": ["hyperbolic_isometry"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "hyperbolic_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
