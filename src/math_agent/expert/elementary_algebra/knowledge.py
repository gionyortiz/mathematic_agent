"""Knowledge base for the Elementary Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "elementary_algebra": (
        "Elementary algebra studies variables, expressions, equations, inequalities, functions, "
        "factoring, exponents, radicals, and basic symbolic reasoning."
    ),
    "variable": "A variable is a symbol that represents an unknown or changeable quantity.",
    "algebraic_expression": (
        "An algebraic expression combines numbers, variables, and operations without necessarily forming an equation."
    ),
    "simplification": "Simplification rewrites an expression in a cleaner equivalent form, often by combining like terms.",
    "expansion": "Expansion distributes multiplication over addition and rewrites products or powers as sums.",
    "factoring": "Factoring rewrites an expression as a product of simpler expressions.",
    "linear_equation": "A linear equation has the variable to the first power and can usually be written as ax+b=c.",
    "inequality": "An inequality compares expressions using <, <=, >, >=.",
    "quadratic_equation": "A quadratic equation has degree 2 and can be written as ax^2+bx+c=0 with a nonzero.",
    "quadratic_formula": "The quadratic formula solves ax^2+bx+c=0 as x=(-b+/-sqrt(b^2-4ac))/(2a).",
    "complete_square": "Completing the square rewrites a quadratic into vertex form a(x-h)^2+k.",
    "slope": "Slope measures rate of change: m=(y2-y1)/(x2-x1).",
    "slope_intercept": "Slope-intercept form is y=mx+b.",
    "system_of_equations": "A system of equations is a set of equations solved together for common variable values.",
    "proportion": "A proportion states that two ratios are equal.",
    "exponents": "Exponent rules include x^a*x^b=x^(a+b) and (x^a)^b=x^(ab).",
    "radicals": "Radicals represent roots. Square radicals can be simplified by extracting perfect-square factors.",
    "absolute_value": "Absolute value measures distance from zero. If |A|=k with k>=0, then A=k or A=-k.",
    "percent_change": "Percent change is ((new-old)/old)*100.",
    "sequences": "Arithmetic and geometric sequences describe ordered lists with constant difference or constant ratio.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["elementary_algebra", "variable", "algebraic_expression"],
    "simplify_expression": ["simplification", "algebraic_expression"],
    "expand_expression": ["expansion", "algebraic_expression"],
    "factor_expression": ["factoring", "algebraic_expression"],
    "evaluate_expression": ["algebraic_expression", "variable"],
    "linear_equation": ["linear_equation"],
    "linear_inequality": ["inequality"],
    "quadratic_equation": ["quadratic_equation", "quadratic_formula"],
    "quadratic_formula": ["quadratic_formula", "quadratic_equation"],
    "complete_square": ["complete_square", "quadratic_equation"],
    "slope_intercept": ["slope_intercept", "slope"],
    "slope_from_points": ["slope"],
    "linear_system_2x2": ["system_of_equations"],
    "proportion_solve": ["proportion"],
    "exponent_multiply": ["exponents"],
    "exponent_power": ["exponents"],
    "radical_simplify": ["radicals"],
    "absolute_value_equation": ["absolute_value"],
    "percent_change": ["percent_change"],
    "arithmetic_sequence": ["sequences"],
    "geometric_sequence": ["sequences"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "elementary_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
