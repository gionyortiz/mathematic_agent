"""Knowledge base for the Intermediate Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "intermediate_algebra": (
        "Intermediate algebra studies symbolic manipulation and equation solving beyond elementary algebra, "
        "including linear systems, quadratics, polynomials, rational expressions, radicals, exponents, logarithms, and functions."
    ),
    "linear_equation": "A linear equation in one variable can often be written as a*x+b=c and solved by isolating x.",
    "linear_inequality": (
        "A linear inequality is solved like a linear equation, except the inequality direction reverses when dividing by a negative number."
    ),
    "linear_system": (
        "A linear system contains multiple linear equations. A 2x2 system has a unique solution when its determinant is nonzero."
    ),
    "slope": "Slope measures rate of change: m=(y2-y1)/(x2-x1).",
    "slope_intercept_form": "Slope-intercept form is y=m*x+b, where m is slope and b is the y-intercept.",
    "quadratic_equation": "A quadratic equation has form a*x^2+b*x+c=0 with a nonzero.",
    "quadratic_formula": "The quadratic formula is x=(-b±sqrt(b^2-4ac))/(2a).",
    "discriminant": "The discriminant D=b^2-4ac determines the number and type of quadratic roots.",
    "quadratic_vertex": "The vertex of y=a*x^2+b*x+c has x-coordinate -b/(2a).",
    "polynomial": "A polynomial is a finite sum of powers of x with coefficients.",
    "polynomial_arithmetic": (
        "Polynomial addition, subtraction, and multiplication operate on coefficients by matching or combining powers."
    ),
    "rational_expression": (
        "A rational expression is a quotient of polynomials and is undefined where the denominator is zero."
    ),
    "radicals": "Radical simplification extracts perfect-square factors from square roots.",
    "absolute_value_equation": (
        "An equation |a*x+b|=c splits into a*x+b=c and a*x+b=-c when c is nonnegative."
    ),
    "arithmetic_sequence": "An arithmetic sequence has common difference d and nth term a_n=a_1+(n-1)d.",
    "geometric_sequence": "A geometric sequence has common ratio r and nth term a_n=a_1*r^(n-1).",
    "exponential_equation": (
        "An exponential equation base^x=value can be solved using logarithms when base>0 and base not equal to 1."
    ),
    "logarithmic_equation": (
        "A logarithmic equation log_base(x)=value is equivalent to x=base^value."
    ),
    "variation": "Direct variation has form y=kx, while inverse variation has form y=k/x.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["intermediate_algebra", "linear_equation", "quadratic_equation"],
    "linear_equation": ["linear_equation"],
    "linear_inequality": ["linear_inequality"],
    "linear_system_2x2": ["linear_system"],
    "slope_from_points": ["slope"],
    "line_slope_intercept": ["slope_intercept_form"],
    "point_slope_line": ["slope_intercept_form", "slope"],
    "quadratic_discriminant": ["discriminant", "quadratic_equation"],
    "quadratic_roots": ["quadratic_formula", "discriminant"],
    "quadratic_vertex": ["quadratic_vertex", "quadratic_equation"],
    "factor_quadratic": ["quadratic_formula", "polynomial"],
    "polynomial_evaluate": ["polynomial"],
    "polynomial_add": ["polynomial_arithmetic"],
    "polynomial_subtract": ["polynomial_arithmetic"],
    "polynomial_multiply": ["polynomial_arithmetic"],
    "rational_evaluate": ["rational_expression", "polynomial"],
    "simplify_square_root": ["radicals"],
    "absolute_value_equation": ["absolute_value_equation"],
    "arithmetic_sequence_nth": ["arithmetic_sequence"],
    "geometric_sequence_nth": ["geometric_sequence"],
    "exponential_equation_solve": ["exponential_equation"],
    "logarithmic_equation_solve": ["logarithmic_equation"],
    "direct_variation": ["variation"],
    "inverse_variation": ["variation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "intermediate_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
