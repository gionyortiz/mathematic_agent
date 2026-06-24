"""Knowledge base for the Calculus Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "calculus": (
        "Calculus studies continuous change and accumulation using limits, derivatives, "
        "integrals, series, and multivariable extensions."
    ),
    "limit": ("A limit describes the value a function approaches as the input approaches a point or infinity."),
    "derivative": (
        "A derivative measures instantaneous rate of change. Geometrically, it is the slope of the tangent line."
    ),
    "higher_derivative": (
        "Higher derivatives measure repeated rates of change, such as acceleration as the derivative of velocity."
    ),
    "integral": (
        "An integral measures accumulation. Indefinite integrals give antiderivatives; definite integrals give net accumulation."
    ),
    "definite_integral": ("A definite integral accumulates signed area or total change over an interval."),
    "critical_point": ("Critical points occur where the derivative is zero or undefined and are candidates for extrema."),
    "optimization": ("Optimization uses derivatives to find maxima, minima, and critical behavior."),
    "tangent_line": ("A tangent line approximates a curve at a point using the derivative as slope."),
    "normal_line": ("A normal line is perpendicular to the tangent line at a point."),
    "average_rate_of_change": (
        "Average rate of change over [a,b] is (f(b)-f(a))/(b-a), the slope of the secant line."
    ),
    "instantaneous_rate_of_change": ("Instantaneous rate of change is the derivative at a point."),
    "velocity": ("Velocity is the derivative of position with respect to time."),
    "acceleration": ("Acceleration is the derivative of velocity, or the second derivative of position."),
    "partial_derivative": (
        "A partial derivative differentiates with respect to one variable while holding others constant."
    ),
    "gradient": ("The gradient is the vector of all first partial derivatives of a scalar function."),
    "jacobian": ("The Jacobian matrix contains first partial derivatives of vector-valued functions."),
    "taylor_polynomial": (
        "A Taylor polynomial approximates a function near a point using derivatives at that point."
    ),
    "accumulation": ("Accumulation describes total change or total quantity gathered over an interval."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["calculus", "derivative", "integral", "limit"],
    "limit": ["limit"],
    "derivative": ["derivative", "instantaneous_rate_of_change"],
    "higher_derivative": ["higher_derivative", "velocity", "acceleration"],
    "indefinite_integral": ["integral", "accumulation"],
    "definite_integral": ["definite_integral", "accumulation"],
    "critical_points": ["critical_point", "optimization", "derivative"],
    "tangent_line": ["tangent_line", "derivative"],
    "normal_line": ["normal_line", "tangent_line"],
    "average_rate_of_change": ["average_rate_of_change"],
    "motion_kinematics": ["velocity", "acceleration", "derivative"],
    "partial_derivative": ["partial_derivative"],
    "gradient": ["gradient", "partial_derivative"],
    "jacobian": ["jacobian", "partial_derivative"],
    "taylor_polynomial": ["taylor_polynomial", "derivative"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "calculus"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
