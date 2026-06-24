"""Knowledge base for the Integral Calculus Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "integral_calculus": (
        "Integral calculus studies accumulation, area, net change, antiderivatives, definite integrals, "
        "and applications such as volume, average value, and arc length."
    ),
    "antiderivative": "An antiderivative of f is a function F such that F'(x)=f(x).",
    "indefinite_integral": (
        "An indefinite integral represents the family of antiderivatives, written with a constant of integration."
    ),
    "definite_integral": (
        "A definite integral gives signed accumulation over an interval and can be interpreted as net area."
    ),
    "fundamental_theorem_of_calculus": (
        "The Fundamental Theorem of Calculus connects derivatives and integrals: if F'=f, then integral_a^b f(x)dx=F(b)-F(a)."
    ),
    "power_rule": "For n!= -1, integral x^n dx = x^(n+1)/(n+1)+C. For n=-1, integral 1/x dx = ln|x|+C.",
    "substitution_rule": (
        "The substitution rule changes variables in an integral, often using u=g(x) and du=g'(x)dx."
    ),
    "riemann_sum": "A Riemann sum approximates a definite integral by summing rectangle areas.",
    "trapezoidal_rule": (
        "The trapezoidal rule approximates an integral by summing trapezoid areas between sampled values."
    ),
    "simpson_rule": "Simpson's rule approximates an integral using quadratic interpolation over pairs of subintervals.",
    "average_value": "The average value of f over [a,b] is (1/(b-a))*integral_a^b f(x)dx.",
    "area_under_curve": "Signed area under a curve is computed by a definite integral.",
    "area_between_curves": (
        "Area between curves is found by integrating upper function minus lower function, with absolute value if curves cross."
    ),
    "disk_method": "The disk method gives volume V=pi*integral [r(x)]^2 dx for rotation around an axis.",
    "washer_method": "The washer method gives volume V=pi*integral (R(x)^2-r(x)^2)dx.",
    "arc_length": "For y=f(x), arc length over [a,b] is integral_a^b sqrt(1+(f'(x))^2)dx.",
    "improper_integral": "An improper integral has an infinite interval or unbounded integrand and is evaluated using limits.",
    "p_integral": "The p-integral integral_a^inf x^(-p)dx converges exactly when p>1.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["integral_calculus", "definite_integral", "fundamental_theorem_of_calculus"],
    "power_antiderivative": ["power_rule", "antiderivative"],
    "power_definite_integral": ["power_rule", "definite_integral"],
    "polynomial_antiderivative": ["antiderivative", "power_rule"],
    "polynomial_definite_integral": ["definite_integral", "power_rule"],
    "exponential_definite_integral": ["definite_integral"],
    "reciprocal_definite_integral": ["power_rule", "definite_integral"],
    "linear_substitution_power_definite": ["substitution_rule"],
    "left_riemann_sum": ["riemann_sum"],
    "right_riemann_sum": ["riemann_sum"],
    "midpoint_rule": ["riemann_sum"],
    "trapezoidal_rule": ["trapezoidal_rule"],
    "simpson_rule": ["simpson_rule"],
    "average_value_from_integral": ["average_value"],
    "average_value_polynomial": ["average_value"],
    "area_between_polynomial_curves": ["area_between_curves"],
    "disk_volume_polynomial": ["disk_method"],
    "washer_volume_polynomials": ["washer_method"],
    "arc_length_line": ["arc_length"],
    "improper_p_integral": ["improper_integral", "p_integral"],
    "ftc_net_change": ["fundamental_theorem_of_calculus"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "integral_calculus"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
