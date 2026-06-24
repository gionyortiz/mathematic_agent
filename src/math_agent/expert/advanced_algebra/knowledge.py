"""Knowledge base for the Advanced Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "advanced_algebra": (
        "Advanced algebra studies symbolic structures, equations, functions, "
        "polynomials, rational expressions, exponents, logarithms, sequences, "
        "series, and recurrence relations."
    ),
    "polynomial": (
        "A polynomial is an expression made of variables, coefficients, and "
        "nonnegative integer exponents."
    ),
    "factoring": "Factoring rewrites an expression as a product of simpler factors.",
    "expansion": "Expansion rewrites products or powers as sums of terms.",
    "quadratic_equation": (
        "A quadratic equation has form ax^2 + bx + c = 0 and can be solved "
        "using the quadratic formula."
    ),
    "discriminant": (
        "For ax^2 + bx + c = 0, the discriminant D = b^2 - 4ac determines "
        "the root type."
    ),
    "rational_expression": (
        "A rational expression is a quotient of polynomial expressions. "
        "Simplification requires factoring and canceling common factors."
    ),
    "radicals": (
        "Radicals involve roots, such as square roots. Simplifying radicals "
        "often requires factoring perfect powers."
    ),
    "exponents": (
        "Exponent rules control how powers combine under multiplication, "
        "division, and repeated exponentiation."
    ),
    "logarithms": (
        "Logarithms are inverse operations to exponentials and convert products "
        "into sums."
    ),
    "functions": "A function maps each input in its domain to exactly one output.",
    "inverse_functions": (
        "An inverse function reverses the original function and requires the "
        "function to be one-to-one on its domain."
    ),
    "sequence": "A sequence is an ordered list of numbers indexed by position.",
    "arithmetic_sequence": (
        "An arithmetic sequence has constant difference d and nth term "
        "a_n = a_1 + (n-1)d."
    ),
    "geometric_sequence": (
        "A geometric sequence has constant ratio r and nth term "
        "a_n = a_1 r^(n-1)."
    ),
    "arithmetic_series": "The sum of an arithmetic series is S_n = n/2(2a_1 + (n-1)d).",
    "geometric_series": "The finite geometric series sum is S_n = a_1(1-r^n)/(1-r), r != 1.",
    "recurrence_relation": "A recurrence relation defines terms of a sequence using previous terms.",
}

RELATED: dict[str, list[str]] = {
    "factor_polynomial": ["factoring", "polynomial"],
    "expand_expression": ["expansion", "polynomial"],
    "solve_quadratic": ["quadratic_equation", "discriminant"],
    "evaluate_polynomial": ["polynomial"],
    "rational_expression_rule": ["rational_expression", "factoring"],
    "arithmetic_sequence_term": ["sequence", "arithmetic_sequence"],
    "geometric_sequence_term": ["sequence", "geometric_sequence"],
    "arithmetic_series_sum": ["arithmetic_series", "arithmetic_sequence"],
    "geometric_series_sum": ["geometric_series", "geometric_sequence"],
    "logarithm_rules": ["logarithms"],
    "exponent_rules": ["exponents"],
    "function_concepts": ["functions", "inverse_functions"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "advanced_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
