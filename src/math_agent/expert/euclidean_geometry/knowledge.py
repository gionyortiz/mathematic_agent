"""Knowledge base for the Euclidean Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "euclidean_geometry": (
        "Euclidean geometry studies flat-space geometry based on points, lines, planes, angles, distances, "
        "congruence, similarity, polygons, circles, and the parallel postulate."
    ),
    "parallel_lines": (
        "In Euclidean geometry, parallel lines in the same plane never intersect and have equal slopes "
        "when represented as nonvertical coordinate lines."
    ),
    "perpendicular_lines": "Two nonvertical lines are perpendicular when their slopes multiply to -1.",
    "distance_formula": "The distance between points (x1,y1) and (x2,y2) is sqrt((x2-x1)^2+(y2-y1)^2).",
    "midpoint_formula": "The midpoint of a segment is ((x1+x2)/2, (y1+y2)/2).",
    "slope": "Slope measures rise over run: m=(y2-y1)/(x2-x1).",
    "lines": "A nonvertical line can be written in slope-intercept form y=mx+b.",
    "pythagorean_theorem": "For a right triangle, a^2+b^2=c^2, where c is the hypotenuse.",
    "triangles": (
        "Euclidean triangle angles sum to 180 degrees, and triangle area can be computed as 1/2 base times height."
    ),
    "triangle_inequality": (
        "A valid triangle has positive side lengths, and the sum of any two sides is greater than the third."
    ),
    "circles": "A circle with radius r has area pi*r^2 and circumference 2*pi*r.",
    "arc_length": "Arc length is s=r*theta, where theta is measured in radians.",
    "sector_area": "Sector area is A=1/2*r^2*theta, where theta is measured in radians.",
    "rectangles": "A rectangle has area width*height and perimeter 2(width+height).",
    "polygons": "A Euclidean polygon with n sides has interior angle sum (n-2)*180 degrees.",
    "regular_polygons": "A regular n-gon has interior angle ((n-2)*180)/n and exterior angle 360/n.",
    "translation": "A translation moves every point by the same vector: (x,y)->(x+dx,y+dy).",
    "rotation": (
        "A rotation about the origin by angle theta maps (x,y) to "
        "(x cos theta - y sin theta, x sin theta + y cos theta)."
    ),
    "reflection": (
        "Reflection across the x-axis maps (x,y)->(x,-y); across the y-axis maps (x,y)->(-x,y)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["euclidean_geometry", "parallel_lines", "distance_formula"],
    "distance": ["distance_formula"],
    "midpoint": ["midpoint_formula"],
    "slope_from_points": ["slope"],
    "line_through_points": ["lines", "slope"],
    "parallel_slopes": ["parallel_lines"],
    "perpendicular_slopes": ["perpendicular_lines"],
    "pythagorean_hypotenuse": ["pythagorean_theorem"],
    "pythagorean_leg": ["pythagorean_theorem"],
    "pythagorean_check": ["pythagorean_theorem"],
    "triangle_area_base_height": ["triangles"],
    "triangle_perimeter": ["triangles", "triangle_inequality"],
    "triangle_missing_angle": ["triangles"],
    "triangle_area_coordinates": ["triangles"],
    "circle_area": ["circles"],
    "circle_circumference": ["circles"],
    "arc_length": ["arc_length", "circles"],
    "sector_area": ["sector_area", "circles"],
    "rectangle_area": ["rectangles"],
    "rectangle_perimeter": ["rectangles"],
    "polygon_interior_sum": ["polygons"],
    "regular_polygon_interior_angle": ["regular_polygons"],
    "regular_polygon_exterior_angle": ["regular_polygons"],
    "translate_point": ["translation"],
    "rotate_point_origin": ["rotation"],
    "reflect_point": ["reflection"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "euclidean_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]