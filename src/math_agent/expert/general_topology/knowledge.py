"""Knowledge base for the General Topology expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "general_topology": (
        "General topology studies abstract properties of space preserved under continuous maps,"
        " including open sets, compactness, connectedness, and separation axioms."
    ),
    "topology": (
        "A topology on a set X is a collection tau of subsets of X containing empty set and X,"
        " closed under arbitrary unions and finite intersections."
    ),
    "open_set": "A set U is open if U belongs to the topology tau.",
    "closed_set": "A set F is closed if its complement X\\F is open.",
    "closure": "The closure cl(A) is the smallest closed set containing A.",
    "interior": "The interior int(A) is the largest open set contained in A.",
    "basis": "A basis B generates a topology where every open set is a union of basis elements.",
    "continuous_map": (
        "A map f : X -> Y is continuous if preimages of open sets in Y are open in X."
    ),
    "homeomorphism": "A homeomorphism is a continuous bijection with continuous inverse.",
    "compactness": "A space is compact if every open cover has a finite subcover.",
    "connectedness": "A space is connected if it cannot be partitioned into two disjoint nonempty open sets.",
    "hausdorff": "A space is Hausdorff (T2) if distinct points have disjoint neighborhoods.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["general_topology", "topology"],
    "open_set_definition": ["open_set", "topology"],
    "closed_set_definition": ["closed_set", "open_set"],
    "closure_finite_topology": ["closure", "closed_set"],
    "interior_finite_topology": ["interior", "open_set"],
    "continuity_definition": ["continuous_map", "topology"],
    "compactness_definition": ["compactness", "open_set"],
    "connectedness_definition": ["connectedness", "open_set"],
    "hausdorff_definition": ["hausdorff"],
    "basis_definition": ["basis", "topology"],
    "homeomorphism_definition": ["homeomorphism", "continuous_map"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["general_topology", "topology"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]
