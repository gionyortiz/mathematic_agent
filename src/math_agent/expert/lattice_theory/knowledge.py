"""Knowledge base for the Lattice Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "lattice_theory": (
        "Lattice theory studies partially ordered sets where every pair has a greatest lower bound (meet) "
        "and least upper bound (join)."
    ),
    "meet_join": "Meet and join generalize intersection/union behavior in many ordered structures.",
    "distributive_lattice": "A lattice is distributive when meet and join distribute over each other.",
    "modular_lattice": "A lattice is modular if x<=z implies x∨(y∧z) = (x∨y)∧z.",
    "boolean_lattice": "The power set of an n-element set with inclusion is a Boolean lattice of size 2^n.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["lattice_theory"],
    "subset_check": ["lattice_theory"],
    "meet": ["meet_join"],
    "join": ["meet_join"],
    "complement": ["boolean_lattice"],
    "rank_subset": ["boolean_lattice"],
    "boolean_lattice_size": ["boolean_lattice"],
    "boolean_hasse_edge_count": ["boolean_lattice"],
    "absorption_check": ["meet_join"],
    "distributive_check": ["distributive_lattice"],
    "modular_check": ["modular_lattice"],
    "chain_height": ["lattice_theory"],
    "bounds_check": ["lattice_theory"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "lattice_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
