"""Knowledge base for the Coordinate Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "coordinate_geometry": (
        "Coordinate geometry studies geometric objects using coordinates, algebraic equations, "
        "and formulas for points, lines, circles, conics, and transformations."
    ),
    "cartesian_plane": (
        "The Cartesian plane represents points by ordered pairs (x,y)."
    ),
    "distance_formula": (
        "The distance between (x1,y1) and (x2,y2) is sqrt((x2-x1)^2+(y2-y1)^2)."
    ),
    "midpoint_formula": (
        "The midpoint is ((x1+x2)/2, (y1+y2)/2)."
    ),
    "slope": (
        "Slope measures rate of change between two points: m=(y2-y1)/(x2-x1)."
    ),
    "line_equation": (
        "A line can be represented as y=mx+b, point-slope form, or standard form ax+by+c=0."
    ),
    "parallel_lines": (
        "Nonvertical parallel lines have equal slopes."
    ),
    "perpendicular_lines": (
        "Nonvertical perpendicular lines have slopes whose product is -1."
    ),
    "point_line_distance": (
        "Distance from point (x0,y0) to line ax+by+c=0 is |ax0+by0+c|/sqrt(a^2+b^2)."
    ),
    "circle_equation": (
        "A circle with center (h,k) and radius r has equation (x-h)^2+(y-k)^2=r^2."
    ),
    "parabola": (
        "A parabola is the set of points equidistant from a focus and directrix."
    ),
    "ellipse": (
        "An ellipse is the set of points whose distances to two foci have constant sum."
    ),
    "hyperbola": (
        "A hyperbola is the set of points whose distances to two foci have constant difference."
    ),
    "translation": (
        "Translation moves every point by adding a fixed vector (dx,dy)."
    ),
    "scaling": (
        "Coordinate scaling multiplies coordinates by scale factors."
    ),
    "rotation": (
        "Rotation around the origin uses x'=x cos(theta)-y sin(theta) and y'=x sin(theta)+y cos(theta)."
    ),
    "shoelace_formula": (
        "The shoelace formula computes polygon area from ordered vertex coordinates."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["coordinate_geometry", "cartesian_plane", "line_equation"],
    "distance": ["distance_formula", "cartesian_plane"],
    "midpoint": ["midpoint_formula", "cartesian_plane"],
    "slope": ["slope", "line_equation"],
    "line_through_two_points": ["line_equation", "slope"],
    "point_slope_line": ["line_equation", "slope"],
    "slope_intercept_line": ["line_equation"],
    "parallel_slopes": ["parallel_lines", "slope"],
    "perpendicular_slopes": ["perpendicular_lines", "slope"],
    "line_intersection": ["line_equation"],
    "point_line_distance": ["point_line_distance", "line_equation"],
    "circle_equation": ["circle_equation"],
    "point_on_circle": ["circle_equation", "distance_formula"],
    "circle_from_diameter": ["circle_equation", "midpoint_formula", "distance_formula"],
    "parabola_equation": ["parabola"],
    "ellipse_equation": ["ellipse"],
    "hyperbola_equation": ["hyperbola"],
    "translate_point": ["translation"],
    "scale_point": ["scaling"],
    "rotate_point": ["rotation"],
    "polygon_area": ["shoelace_formula"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "coordinate_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
