"""Knowledge base for the Arithmetic Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "arithmetic": (
        "Arithmetic studies numbers and basic operations such as addition, subtraction, "
        "multiplication, division, powers, roots, fractions, decimals, ratios, and percentages."
    ),
    "addition": "Addition combines numbers to produce a sum.",
    "subtraction": "Subtraction finds the difference between numbers.",
    "multiplication": "Multiplication is repeated addition or scaling.",
    "division": "Division separates a quantity into equal parts or computes a quotient.",
    "integer_division": "Integer division returns the quotient without the fractional part.",
    "modulo": "Modulo returns the remainder after division.",
    "gcd": "Greatest common divisor is the largest integer that divides both numbers.",
    "lcm": "Least common multiple is the smallest positive integer divisible by both numbers.",
    "factorial": "Factorial n! is the product of all positive integers up to n.",
    "power": "Exponentiation raises a base to a power.",
    "root": "A root reverses exponentiation.",
    "absolute_value": "Absolute value measures distance from zero.",
    "percentage": "A percentage is a number per hundred.",
    "percent_change": "Percent change measures relative change from an old value to a new value.",
    "ratio": "A ratio compares two quantities by division.",
    "proportion": "A proportion states that two ratios are equal.",
    "average": "The arithmetic mean is the sum of values divided by the count.",
    "fraction": "A fraction represents a part-to-whole or quotient relationship.",
    "rounding": "Rounding approximates a number to a specified precision.",
    "scientific_notation": "Scientific notation writes numbers as coefficient times a power of ten.",
    "order_of_operations": (
        "Order of operations evaluates parentheses, exponents, multiplication/division, then addition/subtraction."
    ),
    "comparison": "Comparison determines whether one number is greater than, less than, or equal to another.",
}

RELATED: dict[str, list[str]] = {
    "addition": ["addition", "arithmetic"],
    "subtraction": ["subtraction", "arithmetic"],
    "multiplication": ["multiplication", "arithmetic"],
    "division": ["division", "arithmetic"],
    "integer_division": ["integer_division", "division"],
    "modulo": ["modulo", "division"],
    "gcd": ["gcd", "division"],
    "lcm": ["lcm", "division"],
    "factorial": ["factorial", "arithmetic"],
    "power": ["power"],
    "square_root": ["root", "power"],
    "cube_root": ["root", "power"],
    "nth_root": ["root", "power"],
    "absolute_value": ["absolute_value"],
    "percentage_of": ["percentage"],
    "percent_change": ["percent_change", "percentage"],
    "ratio_simplify": ["ratio"],
    "proportion_solve": ["proportion", "ratio"],
    "average": ["average"],
    "fraction_add": ["fraction", "addition"],
    "fraction_subtract": ["fraction", "subtraction"],
    "fraction_multiply": ["fraction", "multiplication"],
    "fraction_divide": ["fraction", "division"],
    "rounding": ["rounding"],
    "scientific_notation": ["scientific_notation"],
    "compare": ["comparison"],
    "evaluate_expression": ["order_of_operations", "arithmetic"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "arithmetic"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

