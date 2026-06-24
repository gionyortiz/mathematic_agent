"""Knowledge base for the Exterior Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "exterior_algebra": (
        "Exterior algebra extends a vector space with alternating multilinear products called wedges."
    ),
    "wedge_product": "The wedge product is bilinear and antisymmetric: u^v = -(v^u), and u^u = 0.",
    "bivector": "A bivector is a 2-form element; in R^3 it has basis components e12, e13, e23.",
    "alternating": "Alternating means repeated vectors wedge to zero.",
    "antisymmetry": "Antisymmetry means swapping two vectors changes sign.",
    "dimension": "The dimension of k-forms over an n-dimensional space is C(n,k).",
    "hodge_dual": "In R^3, the Hodge dual maps bivectors to vectors and vice versa.",
    "decomposable_bivector": (
        "In R^4, a bivector with Plucker coordinates is decomposable iff p12*p34 - p13*p24 + p14*p23 = 0."
    ),
    "interior_product": "Interior product contracts one slot of a form with a vector, lowering degree by one.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["exterior_algebra", "wedge_product"],
    "wedge_r3": ["wedge_product", "bivector"],
    "alternating_check": ["alternating", "wedge_product"],
    "antisymmetry_check": ["antisymmetry", "wedge_product"],
    "k_form_dimension": ["dimension"],
    "exterior_square_dimension": ["dimension", "bivector"],
    "hodge_dual_bivector_r3": ["hodge_dual", "bivector"],
    "oriented_area_from_wedge": ["wedge_product", "bivector"],
    "decomposable_bivector_check_r4": ["decomposable_bivector", "bivector"],
    "interior_product_vector_bivector_r3": ["interior_product", "bivector"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "exterior_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]