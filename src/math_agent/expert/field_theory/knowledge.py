"""Knowledge base for the Field Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "field_theory": (
        "Field theory studies field extensions, algebraic elements, and structure of finite and infinite fields."
    ),
    "field_axioms": "A field has addition and multiplication with identities and multiplicative inverses for nonzero elements.",
    "prime_field": "Every field has a prime subfield isomorphic to Q or F_p.",
    "finite_field": "A finite field exists iff its size is p^n for prime p and integer n>=1.",
    "extension_degree": "For fields K subset L subset M, degrees multiply: [M:K]=[M:L][L:K].",
    "tower_law": "Tower law describes multiplicativity of extension degrees.",
    "quadratic_irreducibility": "Over Q, x^2+bx+c is irreducible iff its discriminant b^2-4c is not a perfect square.",
    "multiplicative_group": "The nonzero elements of a finite field form a cyclic group of size q-1.",
    "frobenius": "In characteristic p, Frobenius map is x -> x^p.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["field_theory", "field_axioms"],
    "field_axioms_check": ["field_axioms"],
    "prime_field_characteristic": ["prime_field"],
    "finite_field_size_check": ["finite_field"],
    "finite_field_order": ["finite_field"],
    "extension_degree_tower": ["extension_degree", "tower_law"],
    "quadratic_irreducible_over_q": ["quadratic_irreducibility"],
    "multiplicative_group_order": ["multiplicative_group"],
    "frobenius_map_mod_p": ["frobenius", "finite_field"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "field_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]