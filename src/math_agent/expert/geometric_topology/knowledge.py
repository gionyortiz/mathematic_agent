"""Knowledge base for the Geometric Topology expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "geometric_topology": (
        "Geometric topology studies manifolds and embeddings with geometric structures, "
        "including knot theory, surfaces, and 3-manifold decomposition."
    ),
    "knot": "A knot is an embedding of S^1 into R^3 (or S^3) up to ambient isotopy.",
    "link": "A link is a disjoint union of embedded circles in 3-space.",
    "genus": "The genus g of a closed orientable surface equals number of handles; Euler characteristic is 2-2g.",
    "euler_characteristic": "For closed orientable surface, chi = 2 - 2g.",
    "torus_knot": "A torus knot T(p,q) has crossing number min((p-1)q, (q-1)p) for coprime p,q > 1.",
    "bridge_number": "Bridge number counts minimum local maxima in a knot projection direction.",
    "hyperbolic_knot": "A knot is hyperbolic if its complement admits a complete finite-volume hyperbolic metric.",
    "connected_sum": "Connected sum combines manifolds (or knots) by removing balls (or arcs) and gluing boundaries.",
    "dehn_surgery": "Dehn surgery modifies 3-manifolds by cutting a torus boundary and regluing with slope p/q.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["geometric_topology"],
    "surface_euler_from_genus": ["genus", "euler_characteristic"],
    "surface_genus_from_euler": ["genus", "euler_characteristic"],
    "torus_knot_crossing_number": ["torus_knot", "knot"],
    "knot_vs_link_definition": ["knot", "link"],
    "connected_sum_definition": ["connected_sum"],
    "dehn_surgery_definition": ["dehn_surgery"],
    "hyperbolic_knot_definition": ["hyperbolic_knot"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["geometric_topology"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]
