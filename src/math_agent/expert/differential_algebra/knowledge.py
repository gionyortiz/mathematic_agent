"""Knowledge base for the Differential Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "differential_algebra": (
        "Differential algebra studies algebraic structures equipped with derivations, "
        "such as differential rings, differential fields, differential ideals, and differential polynomials."
    ),
    "derivation": (
        "A derivation D is an operator satisfying linearity and the Leibniz rule: D(fg)=D(f)g+fD(g)."
    ),
    "differential_ring": (
        "A differential ring is a ring R equipped with a derivation D:R->R."
    ),
    "differential_field": (
        "A differential field is a field equipped with a derivation."
    ),
    "constants_of_derivation": (
        "The constants of a differential ring or field are elements c such that D(c)=0."
    ),
    "leibniz_rule": (
        "The Leibniz rule is the product rule for derivations: D(fg)=D(f)g+fD(g)."
    ),
    "differential_polynomial": (
        "A differential polynomial is a polynomial in variables and their formal derivatives, such as y0,y1,y2,..."
    ),
    "differential_ideal": (
        "A differential ideal is an ideal closed under the derivation: if f is in I, then D(f) is also in I."
    ),
    "differential_order": (
        "The order of a differential polynomial is the highest derivative order appearing in it."
    ),
    "leader": (
        "The leader of a differential polynomial is the highest-ranked derivative variable appearing in it."
    ),
    "initial": (
        "The initial is the leading coefficient of a differential polynomial when viewed as a polynomial in its leader."
    ),
    "separant": (
        "The separant is the partial derivative of a differential polynomial with respect to its leader."
    ),
    "rank": (
        "A simple differential rank can be represented by the leader and the degree in that leader."
    ),
    "differential_elimination": (
        "Differential elimination removes variables or derivatives from systems of differential polynomial equations."
    ),
    "differential_galois_theory": (
        "Differential Galois theory studies symmetries of differential equations using differential field extensions."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["differential_algebra", "differential_ring", "derivation"],
    "symbolic_derivative": ["derivation"],
    "product_rule": ["leibniz_rule", "derivation"],
    "quotient_rule": ["derivation"],
    "chain_rule": ["derivation"],
    "leibniz_check": ["leibniz_rule", "derivation"],
    "linearity_check": ["derivation"],
    "constant_check": ["constants_of_derivation"],
    "differential_order": ["differential_order", "differential_polynomial"],
    "differential_degree": ["leader", "rank", "differential_polynomial"],
    "differential_monomials": ["differential_polynomial"],
    "is_differential_polynomial": ["differential_polynomial"],
    "separant": ["separant", "leader"],
    "initial": ["initial", "leader"],
    "rank": ["rank", "leader"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "differential_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
