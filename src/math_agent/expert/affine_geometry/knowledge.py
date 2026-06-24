"""Knowledge base for the Affine Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "affine_geometry": (
        "Affine geometry studies properties preserved by affine transformations, "
        "including points, lines, parallelism, ratios along lines, affine combinations, "
        "barycentric coordinates, and collinearity."
    ),
    "affine_space": (
        "An affine space is like a vector space without a fixed origin. Points can be "
        "subtracted to form vectors, and vectors can translate points."
    ),
    "affine_combination": "An affine combination is a weighted sum of points where the weights sum to 1.",
    "midpoint": "The midpoint of two points is their equal-weight affine combination.",
    "collinearity": (
        "Points are collinear if they lie on one affine line. In 2D, three points are "
        "collinear when the determinant of their direction vectors is zero."
    ),
    "parallelism": (
        "Parallelism is preserved under affine transformations. Two 2D direction "
        "vectors are parallel when their determinant is zero."
    ),
    "line_equation": "An affine line can be represented parametrically as P(t) = P0 + t v.",
    "affine_transformation": (
        "An affine transformation has the form x' = A x + b, where A is linear and b "
        "is a translation vector."
    ),
    "translation": "A translation moves every point by the same vector.",
    "scaling": (
        "Scaling multiplies coordinates by scale factors and is an affine transformation "
        "when applied with a linear matrix."
    ),
    "area_scale": (
        "In 2D, the determinant of the linear part of an affine transformation gives "
        "the signed area scale factor."
    ),
    "triangle_area": (
        "Triangle area in 2D can be computed as half the absolute determinant of two "
        "edge vectors."
    ),
    "barycentric_coordinates": (
        "Barycentric coordinates express a point as an affine combination of triangle "
        "vertices with weights summing to 1."
    ),
    "affine_independence": (
        "Points are affine independent if no point lies in the affine span of the others. "
        "In 2D, three points are affine independent when they are not collinear."
    ),
}

RELATED: dict[str, list[str]] = {
    "midpoint": ["midpoint", "affine_combination"],
    "affine_combination_two_points": ["affine_combination", "affine_space"],
    "collinearity_2d": ["collinearity", "triangle_area"],
    "line_through_points": ["line_equation", "affine_space"],
    "parallel_slopes": ["parallelism"],
    "parallel_lines_points": ["parallelism"],
    "triangle_area": ["triangle_area", "area_scale", "affine_independence"],
    "translation": ["translation", "affine_transformation"],
    "scale_point": ["scaling", "affine_transformation"],
    "affine_transform_2d": ["affine_transformation", "area_scale", "parallelism"],
    "barycentric_coordinates_2d": ["barycentric_coordinates", "affine_combination", "triangle_area"],
    "affine_independence_2d": ["affine_independence", "collinearity", "triangle_area"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "affine_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
