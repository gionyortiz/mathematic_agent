"""Knowledge base for the Algebraic Topology Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "algebraic_topology": (
        "Algebraic topology studies topological spaces by assigning algebraic invariants "
        "such as fundamental groups, homology groups, cohomology rings, and Betti numbers."
    ),
    "topological_space": (
        "A topological space is a set equipped with a collection of open sets satisfying "
        "union and finite-intersection axioms."
    ),
    "continuous_map": (
        "A continuous map is a function between topological spaces where inverse images "
        "of open sets are open."
    ),
    "homeomorphism": (
        "A homeomorphism is a continuous bijection with continuous inverse. Homeomorphic "
        "spaces are topologically the same."
    ),
    "homotopy": (
        "A homotopy is a continuous deformation between maps. It captures when maps or "
        "spaces can be continuously transformed into each other."
    ),
    "fundamental_group": "The fundamental group pi_1(X) records loop classes based at a point, up to homotopy.",
    "homology": "Homology groups measure holes in different dimensions using cycles modulo boundaries.",
    "cohomology": "Cohomology is dual to homology and often has extra ring structure through cup products.",
    "betti_numbers": "Betti numbers are ranks of homology groups and count independent holes in each dimension.",
    "euler_characteristic": (
        "Euler characteristic is an alternating invariant. For cells, chi=V-E+F-..., and for homology, "
        "chi=sum((-1)^i b_i)."
    ),
    "simplicial_complex": (
        "A simplicial complex is built from vertices, edges, triangles, and higher-dimensional simplices "
        "glued together consistently."
    ),
    "cw_complex": "A CW complex is built by attaching cells dimension by dimension.",
    "covering_space": (
        "A covering space maps onto another space so that locally it looks like multiple copies "
        "of the base space."
    ),
    "manifold": "A manifold is a space that locally looks like Euclidean space.",
    "surface_classification": "Closed connected surfaces are classified by orientability and genus.",
    "orientable_surface": "A closed orientable surface of genus g has Euler characteristic chi=2-2g.",
    "nonorientable_surface": "A closed nonorientable surface of genus k has Euler characteristic chi=2-k.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["algebraic_topology", "fundamental_group", "homology"],
    "fundamental_group_known_space": ["fundamental_group", "homotopy"],
    "homology_known_space": ["homology", "betti_numbers"],
    "betti_numbers_known_space": ["betti_numbers", "homology"],
    "euler_characteristic_cell_counts": ["euler_characteristic", "simplicial_complex"],
    "euler_characteristic_betti": ["euler_characteristic", "betti_numbers"],
    "surface_invariants": ["surface_classification", "euler_characteristic"],
    "orientable_surface_classification": ["orientable_surface", "surface_classification"],
    "nonorientable_surface_classification": ["nonorientable_surface", "surface_classification"],
    "simplicial_complex_counts": ["simplicial_complex", "euler_characteristic"],
    "connected_components_graph": ["simplicial_complex", "homology", "betti_numbers"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "algebraic_topology"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
