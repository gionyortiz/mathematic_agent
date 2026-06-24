"""Knowledge base for the Discrete Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "discrete_geometry": (
        "Discrete geometry studies finite and discrete geometric structures, including lattices, "
        "grid points, lattice polygons, convex hulls of finite sets, and combinatorial geometry."
    ),
    "lattice_points": "A lattice point is a point whose coordinates are integers.",
    "grid_geometry": "Grid geometry studies distances, adjacency, and shapes on integer-coordinate grids.",
    "manhattan_distance": "Manhattan distance between two grid points is |x2-x1|+|y2-y1|.",
    "chebyshev_distance": (
        "Chebyshev distance is max(|x2-x1|, |y2-y1|), matching king-move distance on a chessboard."
    ),
    "lattice_polygon": "A lattice polygon is a polygon whose vertices are lattice points.",
    "picks_theorem": (
        "Pick's theorem states that for a simple lattice polygon, area A = I + B/2 - 1, where I is interior lattice points and B is boundary lattice points."
    ),
    "boundary_lattice_points": (
        "The number of lattice points on a segment between lattice endpoints is gcd(|dx|,|dy|)+1; polygon boundary counting sums gcd(|dx|,|dy|) over edges."
    ),
    "interior_lattice_points": "Interior lattice point counts for simple lattice polygons can be found with Pick's theorem.",
    "discrete_circle": "A discrete circle lattice search solves x^2+y^2=r^2 over integer coordinates.",
    "primitive_lattice_vector": "A lattice vector (dx,dy) is primitive if gcd(|dx|,|dy|)=1.",
    "lattice_visibility": (
        "Two lattice points are visible to each other if the segment between them contains no other lattice point, equivalently gcd(|dx|,|dy|)=1."
    ),
    "finite_convex_hull": "The convex hull of a finite point set is the smallest convex polygon containing all points.",
    "shoelace_formula": "The shoelace formula computes polygon area from ordered coordinate vertices.",
    "nearest_lattice_point": "The nearest lattice point is often obtained by rounding coordinates, with ties requiring a convention.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["discrete_geometry", "lattice_points", "grid_geometry"],
    "lattice_point_check": ["lattice_points"],
    "manhattan_distance": ["manhattan_distance", "grid_geometry"],
    "chebyshev_distance": ["chebyshev_distance", "grid_geometry"],
    "grid_euclidean_distance": ["grid_geometry"],
    "midpoint_lattice_check": ["lattice_points"],
    "polygon_area": ["shoelace_formula", "lattice_polygon"],
    "boundary_lattice_points_polygon": ["boundary_lattice_points", "lattice_polygon"],
    "pick_theorem_interior_from_area_boundary": ["picks_theorem"],
    "interior_lattice_points_polygon": ["picks_theorem", "interior_lattice_points"],
    "rectangle_lattice_count": ["grid_geometry", "lattice_points"],
    "grid_neighbors": ["grid_geometry"],
    "discrete_circle_lattice_points": ["discrete_circle", "lattice_points"],
    "primitive_vector_check": ["primitive_lattice_vector"],
    "visible_lattice_points": ["lattice_visibility", "primitive_lattice_vector"],
    "convex_hull": ["finite_convex_hull"],
    "polygon_convexity": ["lattice_polygon", "finite_convex_hull"],
    "nearest_lattice_point": ["nearest_lattice_point"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "discrete_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]