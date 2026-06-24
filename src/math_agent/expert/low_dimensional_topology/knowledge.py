"""Knowledge base for the Low-Dimensional Topology Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "low_dimensional_topology": (
        "Low-dimensional topology studies manifolds and knots in dimensions 2, 3, and 4, "
        "including surfaces, knot/link invariants, and decomposition techniques."
    ),
    "surface": "For closed orientable surfaces, Euler characteristic and genus satisfy chi = 2 - 2g.",
    "knot": "Common knot invariants include crossing number, genus bounds, and knot polynomials.",
    "link": "Linking number can be computed as half the signed crossing sum between components.",
    "triangulation": "For a finite cell structure, chi = V - E + F in 2D complexes.",
    "heegaard": "A closed orientable 3-manifold admits a Heegaard splitting of some genus g >= 0.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["low_dimensional_topology"],
    "euler_from_vef": ["triangulation", "surface"],
    "genus_from_chi": ["surface"],
    "chi_from_genus": ["surface"],
    "torus_knot_genus": ["knot"],
    "torus_knot_crossings": ["knot"],
    "linking_number": ["link"],
    "orientable_surface_boundary_rank": ["surface"],
    "heegaard_rank_estimate": ["heegaard"],
    "knot_complement_boundary_tori": ["knot"],
    "connected_sum_genus": ["surface"],
    "connected_sum_chi": ["surface"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "low_dimensional_topology"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
