"""Knowledge base for the Analytic Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "analytic_geometry": (
        "Analytic geometry uses coordinates and algebraic equations to study geometric objects "
        "such as points, lines, circles, conics, surfaces, and trajectories."
    ),
    "distance": ("The distance formula computes Euclidean distance from coordinate differences."),
    "midpoint": ("The midpoint is the average of corresponding coordinates of two points."),
    "slope": ("Slope measures vertical change divided by horizontal change: m=(y2-y1)/(x2-x1)."),
    "line_equation": (
        "A line can be represented by slope-intercept form y=mx+b or implicit form Ax+By+C=0."
    ),
    "point_line_distance": (
        "Distance from point (x0,y0) to line Ax+By+C=0 is |Ax0+By0+C|/sqrt(A^2+B^2)."
    ),
    "circle_equation": ("A circle with center (h,k) and radius r has equation (x-h)^2+(y-k)^2=r^2."),
    "conic_sections": ("Conic sections include circles, ellipses, parabolas, and hyperbolas."),
    "conic_classification": (
        "For Ax^2+Bxy+Cy^2+Dx+Ey+F=0, B^2-4AC helps classify the conic."
    ),
    "intersection": ("Intersections are found by solving geometric equations simultaneously."),
    "vector_geometry": ("A vector between two points is computed by subtracting coordinates."),
    "trajectory_geometry": ("Projectile trajectory equations use parametric coordinates over time."),
    "three_dimensional_geometry": ("3D analytic geometry extends coordinate methods to x, y, and z."),
}

RELATED: dict[str, list[str]] = {
    "distance_2d": ["distance", "analytic_geometry"],
    "distance_3d": ["distance", "three_dimensional_geometry"],
    "midpoint_2d": ["midpoint"],
    "slope_2d": ["slope", "line_equation"],
    "line_through_points": ["line_equation", "slope"],
    "point_line_distance": ["point_line_distance", "line_equation"],
    "circle_from_center_radius": ["circle_equation"],
    "classify_conic": ["conic_classification", "conic_sections"],
    "line_intersection": ["intersection", "line_equation"],
    "circle_line_intersection": ["intersection", "circle_equation", "line_equation"],
    "vector_3d": ["vector_geometry", "three_dimensional_geometry"],
    "projectile_trajectory_point": ["trajectory_geometry", "analytic_geometry"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "analytic_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
