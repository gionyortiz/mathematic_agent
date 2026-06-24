"""Knowledge base for the Fractional Calculus expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fractional_calculus": (
        "Fractional calculus extends differentiation and integration to non-integer orders, often using gamma functions."
    ),
    "fractional_derivative": (
        "For a power x^m, the Riemann-Liouville fractional derivative of order alpha is "
        "Gamma(m+1)/Gamma(m+1-alpha) * x^(m-alpha)."
    ),
    "fractional_integral": (
        "For a power x^m, the fractional integral of order alpha is "
        "Gamma(m+1)/Gamma(m+1+alpha) * x^(m+alpha)."
    ),
    "gamma_function": "The gamma function extends factorials: Gamma(n+1)=n! for nonnegative integers n.",
    "caputo": "Caputo and Riemann-Liouville operators are common fractional derivative definitions.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fractional_calculus", "gamma_function"],
    "fractional_derivative": ["fractional_derivative", "gamma_function"],
    "fractional_integral": ["fractional_integral", "gamma_function"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fractional_calculus"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]