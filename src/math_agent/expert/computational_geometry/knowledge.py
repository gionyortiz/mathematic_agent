"""Knowledge base for the Computational Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computational_geometry": (
        "Computational geometry studies algorithms for geometric objects such as points, lines, "
        "segments, polygons, circles, and spatial structures."
    ),
    "point_vector": ("A 2D point or vector is represented by coordinates [x,y]."),
    "distance": ("Euclidean distance between points is sqrt((x2-x1)^2+(y2-y1)^2)."),
    "orientation_test": (
        "The orientation test uses the sign of the 2D cross product to determine clockwise, counterclockwise, or collinear order."
    ),
    "dot_product": ("The dot product measures projection and angle relation between vectors."),
    "cross_product_2d": ("The 2D cross product x1*y2-y1*x2 gives signed area/orientation."),
    "segment_intersection": ("Segment intersection can be tested using orientations plus collinear endpoint cases."),
    "line_equation": ("A line can be written as ax+by+c=0."),
    "point_line_distance": ("Point-to-line distance equals the parallelogram area divided by line length."),
    "triangle_area": ("Triangle area is half the absolute orientation/cross-product value."),
    "shoelace_formula": ("The shoelace formula computes polygon area from vertex coordinates."),
    "polygon_perimeter": ("Polygon perimeter is the sum of distances between consecutive vertices."),
    "point_in_polygon": ("Ray casting determines point-in-polygon by counting boundary crossings."),
    "convex_hull": ("The convex hull is the smallest convex polygon containing a set of points."),
    "bounding_box": ("An axis-aligned bounding box stores min/max x and y values."),
    "closest_pair": ("The closest-pair problem finds two points with minimum Euclidean distance."),
    "barycentric_coordinates": ("Barycentric coordinates express a point as weighted combination of triangle vertices."),
    "circle_geometry": ("Circle geometry includes point-in-circle tests and circle-circle intersections."),
    "robust_predicates": (
        "Robust geometric predicates handle floating-point precision issues in orientation and intersection tests."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computational_geometry", "point_vector", "robust_predicates"],
    "distance": ["distance", "point_vector"],
    "midpoint": ["point_vector"],
    "dot_product": ["dot_product"],
    "cross_product_2d": ["cross_product_2d", "orientation_test"],
    "orientation": ["orientation_test", "cross_product_2d"],
    "point_on_segment": ["segment_intersection", "orientation_test"],
    "segment_intersection": ["segment_intersection", "orientation_test"],
    "line_equation": ["line_equation"],
    "point_line_distance": ["point_line_distance", "cross_product_2d"],
    "triangle_area": ["triangle_area"],
    "polygon_area": ["shoelace_formula"],
    "polygon_perimeter": ["polygon_perimeter"],
    "point_in_polygon": ["point_in_polygon"],
    "convex_hull": ["convex_hull", "orientation_test"],
    "bounding_box": ["bounding_box"],
    "closest_pair_bruteforce": ["closest_pair"],
    "barycentric_coordinates": ["barycentric_coordinates", "triangle_area"],
    "point_in_circle": ["circle_geometry", "distance"],
    "circle_circle_intersection": ["circle_geometry"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computational_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
