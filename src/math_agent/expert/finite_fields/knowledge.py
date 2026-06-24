"""Knowledge base for the Finite Fields expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "finite_fields": (
        "A finite field GF(p) for prime p has elements {0,...,p-1} with addition and multiplication modulo p."
    ),
    "modular_addition": "In GF(p), addition is performed modulo p.",
    "modular_subtraction": "In GF(p), subtraction is addition of additive inverses modulo p.",
    "modular_multiplication": "In GF(p), multiplication is performed modulo p.",
    "modular_negation": "The additive inverse of a in GF(p) is (-a) mod p.",
    "multiplicative_inverse": "Every nonzero element in GF(p) has a unique multiplicative inverse modulo p.",
    "division": "Division in GF(p) is multiplication by the modular inverse of the denominator.",
    "modular_exponentiation": "Modular exponentiation computes a^k mod p efficiently using repeated squaring.",
    "multiplicative_order": "The multiplicative order of a is the smallest positive k such that a^k = 1 (mod p).",
    "generator_test": "An element is a generator of GF(p)^* exactly when its multiplicative order is p-1.",
    "primitive_elements": "A primitive element generates all nonzero elements of GF(p) under multiplication.",
    "legendre_symbol": "Legendre symbol (a|p) indicates whether a is a quadratic residue modulo odd prime p.",
    "quadratic_residue": "a is a quadratic residue mod p if there exists x with x^2 = a (mod p).",
    "linear_congruence": "For prime p and a != 0 mod p, ax = b (mod p) has unique solution x = a^{-1}b mod p.",
    "affine_maps": "Affine maps over GF(p) have form f(x) = alpha*x + beta modulo p.",
    "polynomial_arithmetic": "Polynomials over GF(p) use coefficient arithmetic modulo p.",
    "polynomial_division": "Polynomial long division over GF(p) returns quotient and remainder with degree(remainder) < degree(divisor).",
    "polynomial_gcd": "Polynomial gcd over GF(p) can be computed with Euclidean algorithm and normalized to monic form.",
    "irreducibility": "Irreducibility over GF(p) can be screened by root tests and stronger algebraic criteria by degree.",
    "discrete_log": "Discrete logarithm table maps field elements to exponents with respect to a primitive generator.",
    "operation_tables": "Addition and multiplication tables list row/column closures in GF(p).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["finite_fields"],
    "field_add": ["modular_addition"],
    "field_subtract": ["modular_subtraction"],
    "field_multiply": ["modular_multiplication"],
    "field_negate": ["modular_negation"],
    "field_inverse": ["multiplicative_inverse"],
    "field_divide": ["division", "multiplicative_inverse"],
    "field_power": ["modular_exponentiation", "modular_multiplication"],
    "multiplicative_order": ["multiplicative_order"],
    "is_generator": ["generator_test", "primitive_elements"],
    "primitive_elements": ["primitive_elements", "generator_test"],
    "legendre_symbol": ["legendre_symbol", "quadratic_residue"],
    "quadratic_residue_check": ["quadratic_residue", "legendre_symbol"],
    "solve_linear_congruence": ["linear_congruence", "multiplicative_inverse"],
    "affine_map_eval": ["affine_maps"],
    "poly_add": ["polynomial_arithmetic"],
    "poly_subtract": ["polynomial_arithmetic"],
    "poly_multiply": ["polynomial_arithmetic"],
    "poly_divmod": ["polynomial_division", "polynomial_arithmetic"],
    "poly_mod": ["polynomial_division", "polynomial_arithmetic"],
    "poly_gcd": ["polynomial_gcd", "polynomial_division"],
    "poly_eval": ["polynomial_arithmetic"],
    "irreducible_root_test": ["irreducibility", "polynomial_arithmetic"],
    "irreducible_quadratic": ["irreducibility", "quadratic_residue"],
    "discrete_log_table": ["discrete_log", "primitive_elements"],
    "addition_table_row": ["operation_tables", "modular_addition"],
    "multiplication_table_row": ["operation_tables", "modular_multiplication"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "finite_fields"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]