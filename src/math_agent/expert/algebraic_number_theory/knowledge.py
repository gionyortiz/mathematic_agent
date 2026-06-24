"""Knowledge base for the Algebraic Number Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "algebraic_number_theory": (
        "Algebraic number theory studies number fields, algebraic integers, ideals, "
        "rings of integers, field norms, field traces, discriminants, units, and "
        "prime behavior in extensions of the rational numbers."
    ),
    "algebraic_number": (
        "An algebraic number is a complex number that is a root of a nonzero polynomial "
        "with rational coefficients."
    ),
    "algebraic_integer": "An algebraic integer is a root of a monic polynomial with integer coefficients.",
    "number_field": "A number field is a finite extension of the rational numbers Q.",
    "quadratic_field": "A quadratic field has the form Q(sqrt(d)) where d is squarefree and not equal to 1.",
    "ring_of_integers": "The ring of integers of a number field is the set of algebraic integers inside that field.",
    "minimal_polynomial": (
        "The minimal polynomial of an algebraic number is the monic irreducible polynomial "
        "over Q having that number as a root."
    ),
    "field_norm": "The field norm multiplies all conjugates of an algebraic number.",
    "field_trace": "The field trace adds all conjugates of an algebraic number.",
    "discriminant": "The discriminant measures arithmetic ramification and helps determine prime splitting.",
    "unit": (
        "A unit is an invertible algebraic integer. In many rings of integers, norm plus or minus one is a unit criterion."
    ),
    "ideal": "Ideals generalize divisibility in rings of integers and allow unique factorization of ideals.",
    "prime_splitting": (
        "Prime splitting describes how a rational prime factors in the ring of integers of a number field."
    ),
    "legendre_symbol": (
        "The Legendre symbol (a/p) indicates whether a is a quadratic residue modulo an odd prime p."
    ),
    "quadratic_residue": "A quadratic residue modulo p is a number congruent to a square modulo p.",
    "euler_phi": "Euler's totient function phi(n) counts positive integers up to n that are coprime to n.",
    "modular_inverse": "A modular inverse of a modulo m is a number b such that ab is congruent to 1 mod m.",
    "pell_equation": "Pell equations have form x squared minus d y squared equals 1 for nonsquare positive integer d.",
    "class_group": "The class group measures failure of unique factorization in the ring of integers.",
    "dedekind_domain": (
        "A Dedekind domain is a ring where every nonzero proper ideal factors uniquely into prime ideals."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["algebraic_number_theory", "number_field", "algebraic_integer"],
    "minimal_polynomial_sqrt": ["minimal_polynomial", "algebraic_number"],
    "quadratic_field": ["quadratic_field", "ring_of_integers", "discriminant"],
    "quadratic_discriminant": ["discriminant", "quadratic_field"],
    "quadratic_norm": ["field_norm", "quadratic_field"],
    "quadratic_trace": ["field_trace", "quadratic_field"],
    "unit_from_norm": ["unit", "field_norm"],
    "legendre_symbol": ["legendre_symbol", "quadratic_residue"],
    "quadratic_residue": ["quadratic_residue", "legendre_symbol"],
    "prime_splitting_quadratic": ["prime_splitting", "discriminant", "legendre_symbol"],
    "euler_phi": ["euler_phi"],
    "modular_inverse": ["modular_inverse"],
    "pell_small_search": ["pell_equation", "unit", "quadratic_field"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "algebraic_number_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
