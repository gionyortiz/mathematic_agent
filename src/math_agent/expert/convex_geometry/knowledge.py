"""Knowledge base for the Convex Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "convex_geometry": (
        "Convex geometry studies convex sets and their geometric structure, including convex hulls, "
        "polytopes, halfspaces, support functions, separating hyperplanes, and Minkowski sums."
    ),
    "convex_set": (
        "A set C is convex if for any x,y in C and lambda in [0,1], the point lambda*x+(1-lambda)*y is in C."
    ),
    "convex_hull": (
        "The convex hull of a set of points is the smallest convex set containing all those points."
    ),
    "convex_polygon": (
        "A convex polygon is a polygon where every line segment between two points in the polygon stays inside it."
    ),
    "convex_combination": (
        "A convex combination is a weighted sum of points using nonnegative weights that sum to 1."
    ),
    "halfspace": (
        "A halfspace is a set of points satisfying a linear inequality, such as n dot x <= b."
    ),
    "separating_hyperplane_theorem": (
        "If two disjoint convex sets satisfy mild conditions, there exists a hyperplane that separates them."
    ),
    "support_function": (
        "The support function of C is sigma_C(u)=sup_{x in C} u dot x."
    ),
    "minkowski_sum": (
        "The Minkowski sum A+B is {a+b : a in A, b in B}."
    ),
    "projection": (
        "Projection onto a convex set returns the nearest point in Euclidean distance."
    ),
    "simplex": (
        "A simplex is the convex hull of affinely independent points."
    ),
    "barycentric_coordinates": (
        "Barycentric coordinates represent a point as affine weights relative to simplex vertices."
    ),
    "caratheodory_theorem": (
        "Any point in the convex hull in R^d can be represented by at most d+1 points."
    ),
    "helly_theorem": (
        "For convex sets in R^d, if every subfamily of size d+1 intersects, the full family intersects."
    ),
    "convex_box": (
        "An axis-aligned box is a convex polytope defined by coordinate-wise bounds."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["convex_geometry", "convex_set", "convex_hull"],
    "convex_combination_point": ["convex_combination", "convex_set"],
    "convex_weights_check": ["convex_combination"],
    "convex_hull": ["convex_hull", "convex_set"],
    "polygon_convexity": ["convex_polygon", "convex_set"],
    "point_in_convex_polygon": ["convex_polygon", "halfspace"],
    "halfspace_membership": ["halfspace"],
    "support_polygon": ["support_function", "convex_polygon"],
    "minkowski_sum_polygons": ["minkowski_sum", "convex_hull"],
    "projection_box": ["projection", "convex_box"],
    "distance_box": ["projection", "convex_box"],
    "separating_hyperplane_two_points": ["separating_hyperplane_theorem"],
    "segment_membership": ["convex_set"],
    "simplex_area_2d": ["simplex"],
    "barycentric_coordinates_triangle": ["barycentric_coordinates", "simplex"],
    "box_volume": ["convex_box"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "convex_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
