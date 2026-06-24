"""Knowledge base for the Knot Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "knot_theory": (
        "Knot theory studies embeddings of circles in 3-space up to ambient isotopy, "
        "using diagrammatic and algebraic invariants to distinguish knot types."
    ),
    "crossing_number": "The crossing number is the minimum number of crossings among all diagrams of a knot.",
    "writhe": "Writhe is the signed crossing sum of an oriented knot diagram and is not isotopy invariant.",
    "seifert_genus": "The Seifert genus is the minimum genus among orientable surfaces bounded by a knot.",
    "torus_knot": "A torus knot T(p,q) wraps p and q times around the longitudinal and meridional cycles of a torus.",
    "linking_number": "Linking number measures signed interlinking between two oriented components.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["knot_theory"],
    "crossing_count": ["crossing_number"],
    "writhe": ["writhe"],
    "seifert_euler_characteristic": ["seifert_genus"],
    "seifert_genus_from_diagram": ["seifert_genus"],
    "unknot_check": ["crossing_number"],
    "alternating_check": ["knot_theory"],
    "connected_sum_crossing_bound": ["crossing_number"],
    "torus_knot_genus": ["torus_knot"],
    "torus_knot_crossing_number": ["torus_knot", "crossing_number"],
    "alexander_degree_genus_lower_bound": ["seifert_genus"],
    "unknotting_number_signature_lower_bound": ["knot_theory"],
    "linking_number_from_crossings": ["linking_number"],
    "braid_writhe": ["writhe"],
    "mirror_writhe": ["writhe"],
    "jones_span_crossing_lower_bound": ["crossing_number"],
    "hyperbolic_flag": ["knot_theory"],
    "gauss_code_crossing_count": ["crossing_number"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "knot_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
